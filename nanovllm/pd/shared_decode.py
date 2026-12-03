"""Shared TP=1 Decode pool: CPU admission broker and independent D loops.

The manager process carries metadata only. KV travels directly P->D through
pair-specific device transports. Credits include all future decode KV pages.
"""
from collections import deque
from multiprocessing import get_context
from multiprocessing.managers import BaseManager
from threading import Condition
import time
import math


class DecodeBroker:
    def __init__(self, pages, max_requests, producers=(0, 1, 2, 3), decoders=(4, 5, 6, 7)):
        if pages < 1 or max_requests < 1:
            raise ValueError('Positive Decode capacity required')
        self.pages, self.max_requests = pages, max_requests
        self.producers, self.decoders = tuple(producers), tuple(decoders)
        self.condition = Condition()
        self.pending = deque()
        self.tickets = {}
        self.submitted = {p: 0 for p in producers}
        self.acknowledged = {p: 0 for p in producers}
        self.finished = set()
        self.credits = {d: (pages, max_requests) for d in decoders}
        self.assigned_counts = {d: 0 for d in decoders}
        self.seen_requests = set()
        self.local_scheduling = "fcfs"
        self.max_wait_seconds = 1.0
        self.clock = time.perf_counter
        self.placement = "load"
        self.round_robin_cursor = 0
        self.routing_events = []
        self.uncalibrated = set()
        self.events = []
        self.resource_updated_at = {d: None for d in decoders}

    def configure_placement(self, policy):
        # Compatibility alias for existing launch scripts; audit uses the new name.
        if policy == 'predicted-best-fit':
            policy = 'predicted-shortest-queue'
        with self.condition:
            if policy not in ('load', 'predicted-shortest-queue', 'round-robin') or self.seen_requests:
                raise ValueError('Invalid policy or placement already started')
            self.placement = policy

    def configure_local_scheduling(self, policy='sjf-aging', max_wait_seconds=1.0):
        with self.condition:
            if self.seen_requests or policy not in ('fcfs', 'sjf-aging'):
                raise ValueError('Invalid local scheduling configuration')
            if not math.isfinite(max_wait_seconds) or max_wait_seconds < 0:
                raise ValueError('Invalid D waiting threshold')
            if policy == 'sjf-aging' and self.placement != 'predicted-shortest-queue':
                raise ValueError('SJF requires per-request predicted routing')
            self.local_scheduling, self.max_wait_seconds = policy, max_wait_seconds

    def _waiting_reservations(self):
        # Derive from live tickets so retries cannot charge twice, and admission
        # (removing a pending ticket) automatically releases its logical charge.
        reserved = {d: 0 for d in self.decoders}
        for ticket in self.pending:
            item = self.tickets[ticket]
            if 'routing_target' in item:
                reserved[item['routing_target']] += item['logical_reserved_pages']
        return reserved

    def _effective_routing_pages(self):
        reserved = self._waiting_reservations()
        return {d: max(0, pages - reserved[d]) for d, (pages, _) in self.credits.items()
                if self.resource_updated_at[d] is not None}

    def _route_pending(self):
        if any(self.resource_updated_at[d] is None for d in self.decoders):
            return
        for ticket in self.pending:
            item = self.tickets[ticket]
            if 'routing_target' in item:
                continue
            # Refresh after EVERY routed request under the same condition lock.
            resources = self._effective_routing_pages()
            waiting = {d: sum(self.tickets[t]['requests'] for t in self.pending
                              if self.tickets[t].get('routing_target') == d)
                       for d in self.decoders}
            needed = None if self.placement == 'round-robin' else item['header']['predicted_kv_pages'][0]
            if needed is None:
                target = self.decoders[self.round_robin_cursor % len(self.decoders)]
                self.round_robin_cursor += 1
                reason, candidates = ('baseline_rr' if self.placement == 'round-robin' else 'prediction_fallback_rr'), dict(resources)
            else:
                candidates = {d: n for d, n in resources.items() if n >= needed}
                if candidates:
                    target = min(candidates, key=lambda d: (waiting[d], d))
                    reason = 'shortest_feasible_queue'
                else:
                    candidates = dict(resources)
                    target = min(resources, key=lambda d: (-resources[d], d))
                    reason = 'no_feasible_max_capacity'
            item.update(routing_target=target, routing_reason=reason,
                        routing_candidates=candidates,
                        routing_waiting_requests={d: waiting[d] for d in candidates},
                        logical_reserved_pages=item['pages'] if needed is None else needed,
                        queued_at=self.clock(),
                        queue_order=len(self.routing_events))
            self.routing_events.append(dict(ticket=ticket, decoder=target,
                reason=reason, predicted_pages=needed, candidate_effective_pages=candidates,
                candidate_waiting_requests={d: waiting[d] for d in candidates},
                queued_at=item['queued_at'], queue_order=item['queue_order'],
                logical_reserved_pages=item['logical_reserved_pages'],
                effective_pages_after_route=self._effective_routing_pages()[target]))

    def local_queue_snapshot(self):
        from nanovllm.pd.local_queue import scheduling_key
        with self.condition:
            now = self.clock()
            result = {}
            for d in self.decoders:
                items = [self.tickets[t] for t in self.pending
                         if self.tickets[t].get('routing_target') == d]
                key = (lambda x: scheduling_key(x, now, self.max_wait_seconds)) if self.local_scheduling == 'sjf-aging' else (lambda x: x['queue_order'])
                result[d] = [dict(ticket=x['ticket'], case_ids=x['header']['case_ids'],
                                 priority=self.local_scheduling == 'sjf-aging' and now-x['queued_at'] >= self.max_wait_seconds,
                                 waiting_seconds=now-x['queued_at']) for x in sorted(items, key=key)]
            return result

    def _resource_state(self):
        """Caller holds condition. Credits exclude assigned, unimported handoffs.

        Active requests already own their full output-budget physical pages;
        never subtract those pages a second time as logical reservations.
        This is last-known state, not a synchronous query of GPU memory.
        """
        now = time.perf_counter()
        waiting_reserved = self._waiting_reservations()
        states = {}
        for d in self.decoders:
            inflight = [t for t in self.tickets.values()
                        if t['decoder'] == d and not t['imported']]
            reserved = sum(t['pages'] for t in inflight)
            incoming = sum(t['requests'] for t in inflight)
            effective, available_slots = self.credits[d]
            physical_free = effective + reserved
            updated = self.resource_updated_at[d]
            states[d] = dict(
                decoder=d, decode_instance=d - 4, total_blocks=self.pages,
                physical_free_blocks=physical_free,
                allocated_blocks=self.pages - physical_free,
                reserved_unimported_blocks=reserved,
                reserved_waiting_blocks=waiting_reserved[d],
                admission_free_blocks=effective,
                effective_free_blocks=max(0, effective - waiting_reserved[d]),
                reservation_deficit_blocks=max(0, waiting_reserved[d] - effective),
                max_active_requests=self.max_requests,
                active_requests=self.max_requests - available_slots - incoming,
                incoming_requests=incoming, available_request_slots=available_slots,
                local_waiting_requests=sum(self.tickets[t]['requests'] for t in self.pending
                                           if self.tickets[t].get('routing_target') == d),
                initialized=updated is not None,
                updated_at=updated,
                age_seconds=None if updated is None else now - updated)
        return states

    def resource_snapshot(self):
        """Read-only routing telemetry; allocation must recheck under broker lock."""
        with self.condition:
            return dict(decoders=self._resource_state(),
                        global_pending_requests=sum(self.tickets[t]['requests'] for t in self.pending),
                        reservation_mode='predicted_waiting_then_full_cap_physical',
                        local_waiting_queues_enabled=self.placement in ('predicted-shortest-queue', 'round-robin'))

    def configure_calibration(self, alpha=0.1, window=500):
        from nanovllm.pd.calibration import CompletionCalibrator
        with self.condition:
            if hasattr(self, 'calibrator'):
                raise ValueError('Calibration already configured')
            self.calibrator = CompletionCalibrator(alpha, window)

    def calibrate(self, ids, predictions, output_cap):
        with self.condition:
            if len(ids) != len(predictions) or len(set(ids)) != len(ids):
                raise ValueError('Prediction batch mismatch')
            if any(i in self.calibrator.seen for i in ids):
                raise ValueError('Duplicate prediction')
            if (type(output_cap) is not int or output_cap < 1 or
                    any(type(p) is not int or p < 0 for p in predictions)):
                raise ValueError('Invalid prediction values')
            return [self.calibrator.estimate(i, p, output_cap) for i, p in zip(ids, predictions)]

    def prediction_fallback(self, request_id):
        with self.condition:
            if request_id in self.calibrator.seen or request_id in self.uncalibrated:
                raise ValueError('Duplicate prediction/fallback')
            self.uncalibrated.add(request_id)

    def calibration_complete(self, request_id, actual):
        with self.condition:
            if request_id in self.uncalibrated:
                self.uncalibrated.remove(request_id)
                return
            self.calibrator.complete(request_id, actual)

    def calibration_snapshot(self):
        with self.condition:
            return self.calibrator.snapshot()

    def configure_client(self, cases, concurrency, routing, threshold, epoch):
        with self.condition:
            if hasattr(self, 'client') or concurrency < 1:
                raise ValueError('Invalid client configuration')
            self.client = dict(pending=deque(cases), active=set(), completed=set(),
                               queues={p: deque() for p in self.producers},
                               counters={'short': 0, 'long': 0, 'mixed': 0},
                               concurrency=concurrency, routing=routing, threshold=threshold,
                               epoch=epoch, events=[])
            self._refill_client(epoch)

    def _refill_client(self, now):
        c = self.client
        while c['pending'] and len(c['active']) < c['concurrency']:
            case = dict(c['pending'].popleft())
            kind = ('short' if len(case['prompt_token_ids']) < c['threshold'] else 'long')
            if c['routing'] == 'round-robin':
                kind = 'mixed'
            pool = {'short': (0, 1), 'long': (2, 3), 'mixed': (0, 1, 2, 3)}[kind]
            producer = pool[c['counters'][kind] % len(pool)]
            c['counters'][kind] += 1
            case['arrival_offset_ms'] = (now - c['epoch']) * 1000
            c['active'].add(case['id'])
            c['queues'][producer].append(case)
            c['events'].append(dict(kind='submit', id=case['id'], time=now,
                                    outstanding=len(c['active']), producer=producer))
        self.condition.notify_all()

    def client_poll(self, producer):
        with self.condition:
            c = self.client
            cases = list(c['queues'][producer])
            c['queues'][producer].clear()
            return cases, not c['pending'] and not c['active']

    def client_complete(self, ids):
        with self.condition:
            if not hasattr(self, 'client'):
                return
            c = self.client
            for case_id in ids:
                if case_id not in c['active']:
                    raise ValueError('Duplicate or unsubmitted completion')
                c['active'].remove(case_id)
                c['completed'].add(case_id)
                now = time.perf_counter()
                c['events'].append(dict(kind='complete', id=case_id, time=now,
                                        outstanding=len(c['active'])))
                self._refill_client(now)

    def client_snapshot(self):
        with self.condition:
            if not hasattr(self, 'client'):
                return None
            c = self.client
            return dict(concurrency=c['concurrency'], completed=len(c['completed']),
                        outstanding=len(c['active']), pending=len(c['pending']), events=c['events'])

    def submit(self, producer, header, required_pages):
        with self.condition:
            if producer not in self.submitted or producer in self.finished:
                raise ValueError('Invalid or finished producer')
            index = self.submitted[producer]
            ids = header['case_ids']
            if header['index'] != index or not ids or len(ids) > self.max_requests:
                raise ValueError('Invalid source index or Decode request capacity')
            if not 0 < required_pages <= self.pages:
                raise ValueError('Handoff exceeds Decode page capacity')
            if len(set(ids)) != len(ids) or self.seen_requests.intersection(ids):
                raise ValueError('Duplicate request in shared pool')
            if self.placement == 'predicted-shortest-queue':
                predicted = header.get('predicted_kv_pages')
                if len(ids) != 1 or not isinstance(predicted, list) or len(predicted) != 1:
                    raise ValueError('Predicted routing requires one calibrated request per handoff')
                if predicted[0] is None and header.get('prediction_status', ['ready'])[0] in ('timeout', 'error'):
                    pass
                elif type(predicted[0]) is not int or not 0 < predicted[0] <= required_pages:
                    raise ValueError('Invalid predicted KV budget')
            ticket = f'{producer}:{index}'
            self.tickets[ticket] = dict(ticket=ticket, producer=producer, header=header,
                                        pages=required_pages, requests=len(ids), decoder=None,
                                        imported=False)
            self.pending.append(ticket)
            self.submitted[producer] += 1
            self.seen_requests.update(ids)
            self.condition.notify_all()
            return ticket

    def take(self, decoder, free_pages, free_slots):
        """Atomically choose a fitting handoff for the least-loaded eligible D.

        No request length class or producer affinity is used. Assigned credits
        are deducted before a producer is notified, so concurrent polls cannot
        oversubscribe a D. Full short batches may wait for enough slots while
        smaller handoffs that fit continue to make progress.
        """
        with self.condition:
            if decoder not in self.credits or not (0 <= free_pages <= self.pages and
                                                    0 <= free_slots <= self.max_requests):
                raise ValueError('Invalid Decode credits')
            if any(t['decoder'] == decoder and not t['imported'] for t in self.tickets.values()):
                raise ValueError('Previous handoff must finish before another admission')
            self.credits[decoder] = (free_pages, free_slots)
            self.resource_updated_at[decoder] = time.perf_counter()
            ordered = list(self.pending)
            if self.placement in ('predicted-shortest-queue', 'round-robin'):
                self._route_pending()
                ordered = [t for t in self.pending if self.tickets[t].get('routing_target') == decoder]
                if self.local_scheduling == 'sjf-aging':
                    from nanovllm.pd.local_queue import scheduling_key
                    now = self.clock()
                    ordered.sort(key=lambda t: scheduling_key(self.tickets[t], now, self.max_wait_seconds))
                # Both FIFO and priority/SJF obey their selected queue head.
                ordered = ordered[:1]
            for ticket in ordered:
                item = self.tickets[ticket]
                candidate_pages = None
                if self.placement in ('predicted-shortest-queue', 'round-robin'):
                    target = item['routing_target']
                    candidate_pages = item['routing_candidates']
                    # Routing is fixed; underlying capacity admission applies
                    # backpressure until the selected D can safely import KV.
                    pages, slots = self.credits[target]
                    if pages < item['pages'] or slots < item['requests']:
                        continue
                else:
                    eligible = [d for d, (pages, slots) in self.credits.items()
                                if pages >= item['pages'] and slots >= item['requests']]
                    if not eligible:
                        continue
                    target = min(eligible, key=lambda d: (
                        self.max_requests - self.credits[d][1],
                        self.pages - self.credits[d][0], self.assigned_counts[d], d))
                if target != decoder:
                    continue
                pages, slots = self.credits[decoder]
                self.credits[decoder] = (pages - item['pages'], slots - item['requests'])
                self.pending.remove(ticket)
                item['decoder'] = decoder
                if self.local_scheduling == 'sjf-aging':
                    wait = self.clock() - item['queued_at']
                    item['header']['local_dispatch'] = dict(wait_seconds=wait,
                        priority=wait >= self.max_wait_seconds, policy=self.local_scheduling,
                        queue_order=item['queue_order'])
                self.assigned_counts[decoder] += 1
                self.events.append(dict(ticket=ticket, producer=item['producer'], decoder=decoder,
                                        case_ids=list(item['header']['case_ids']),
                                        admitted_at=self.clock(),
                                        reserved_pages=item['pages'], requests=item['requests'],
                                        released_waiting_reservation=item.get('logical_reserved_pages', 0),
                                        placement=self.placement, routing_reason=item.get('routing_reason', 'load'),
                                        candidate_effective_pages=candidate_pages,
                                        candidate_waiting_requests=item.get('routing_waiting_requests'),
                                        predicted_pages=item['header'].get('predicted_kv_pages'),
                                        local_dispatch=item['header'].get('local_dispatch'),
                                        resource_after_reservation=self._resource_state()[decoder]))
                self.condition.notify_all()
                return dict(item)
            if len(self.finished) == len(self.producers) and not self.pending and not any(
                    not t['imported'] for t in self.tickets.values()):
                return dict(kind='end')
            return None

    def _wait(self, ticket, predicate, timeout):
        deadline = time.monotonic() + timeout
        while not predicate(self.tickets[ticket]):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Timed out waiting for shared handoff {ticket}')
            self.condition.wait(remaining)
        return self.tickets[ticket]

    def wait_any_assignment(self, tickets, timeout):
        with self.condition:
            deadline = time.monotonic() + timeout
            while True:
                for ticket in tickets:
                    if self.tickets[ticket]['decoder'] is not None:
                        return ticket, self.tickets[ticket]['decoder']
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Waiting for assigned handoff')
                self.condition.wait(remaining)

    def wait_assignment(self, ticket, timeout):
        with self.condition:
            return self._wait(ticket, lambda t: t['decoder'] is not None, timeout)['decoder']

    def imported(self, ticket, decoder):
        with self.condition:
            item = self.tickets[ticket]
            if item['decoder'] != decoder or item['imported']:
                raise ValueError('Wrong or duplicate handoff acknowledgment')
            item['imported'] = True
            self.resource_updated_at[decoder] = time.perf_counter()
            self.condition.notify_all()

    def wait_imported(self, ticket, timeout):
        with self.condition:
            item = self._wait(ticket, lambda t: t['imported'], timeout)
            self.acknowledged[item['producer']] += 1
            del self.tickets[ticket]
            self.condition.notify_all()

    def producer_done(self, producer, batches):
        with self.condition:
            if producer in self.finished or producer not in self.submitted:
                raise ValueError('Unknown or duplicate producer completion')
            if batches != self.submitted[producer] or batches != self.acknowledged[producer]:
                raise ValueError('Producer still has unacknowledged handoffs')
            self.finished.add(producer)
            self.condition.notify_all()

    def wait_for_work(self, timeout=0.001):
        with self.condition:
            self.condition.wait(timeout)

    def snapshot(self):
        with self.condition:
            return dict(submitted=dict(self.submitted), acknowledged=dict(self.acknowledged),
                        finished=sorted(self.finished), pending=len(self.pending),
                        outstanding=len(self.tickets), assignments=list(self.events),
                        resources=self._resource_state(), routing_decisions=list(self.routing_events))


_BROKER = None


def _initialize_broker(pages, max_requests):
    global _BROKER
    _BROKER = DecodeBroker(pages, max_requests)


def _get_broker():
    return _BROKER


class BrokerManager(BaseManager):
    pass


BrokerManager.register('get_broker', callable=_get_broker)


def start_broker(pages, max_requests, authkey):
    # spawn avoids forking an already initialized CUDA runtime.
    manager = BrokerManager(address=('127.0.0.1', 0), authkey=authkey,
                            ctx=get_context('spawn'))
    manager.start(initializer=_initialize_broker, initargs=(pages, max_requests))
    return manager, manager.get_broker()


def connect_broker(address, authkey):
    manager = BrokerManager(address=address, authkey=authkey)
    manager.connect()
    return manager, manager.get_broker()


def run_shared_decode_loop(*, broker, rank, manager, max_requests, receive,
                           forward, eos, ignore_eos, output_tokens, sync,
                           clock=time.perf_counter, on_complete=None, on_length_complete=None):
    """Import at token-step boundaries, then decode all active requests together.

    receive(item) reserves/imports KV and returns (seqs, report). Every sequence
    owns its full output-budget pages. Finished sequences release immediately;
    new handoffs may join unfinished ones regardless of P or prompt class.
    """
    active, reports, step_batches = [], [], []
    released = set()
    live_sequences = {}
    try:
        while True:
            drained = False
            # Bound intake by max_requests so a sustained arrival stream cannot
            # indefinitely postpone an already-active decode step.
            for _ in range(max_requests):
                item = broker.take(rank, len(manager.free_block_ids), max_requests - len(active))
                if item is None:
                    break
                if item.get('kind') == 'end':
                    drained = True
                    break
                seqs, report = receive(item)
                reports.append(report)
                report['token_ids'] = [[t] for t in report['first']]
                report['token_times'] = [[report.get('first_ready', report['consumer_first_ready'])] for _ in seqs]
                report['completion_times'] = [report['consumer_first_ready']] * len(seqs)
                report['decode_step_seconds'] = []
                for index, (seq, token) in enumerate(zip(seqs, report['first'])):
                    live_sequences[seq.seq_id] = seq
                    seq.append_token(token)
                    if output_tokens == 1 or (not ignore_eos and token == eos):
                        manager.deallocate(seq)
                        released.add(seq.seq_id)
                        if on_length_complete is not None:
                            on_length_complete(report['case_ids'][index], len(report['token_ids'][index]))
                        if on_complete is not None:
                            on_complete([report['case_ids'][index]])
                    else:
                        active.append((seq, report, index))
                broker.imported(item['ticket'], rank)
                if len(active) == max_requests:
                    break
            if active:
                sync()
                tick = clock()
                tokens = forward([seq for seq, _, _ in active], False)
                sync()
                emitted = clock()
                if len(tokens) != len(active):
                    raise ValueError('Decode output count mismatch')
                step_batches.append(dict(batch_size=len(active),
                                         case_ids=[r['case_ids'][i] for _, r, i in active],
                                         producers=sorted({r['prefill_instance'] for _, r, _ in active}),
                                         seconds=emitted - tick))
                remaining, seen_reports = [], set()
                for (seq, report, index), token in zip(active, tokens):
                    seq.append_token(token)
                    report['token_ids'][index].append(token)
                    report['token_times'][index].append(emitted)
                    report['completion_times'][index] = emitted
                    if id(report) not in seen_reports:
                        report['decode_step_seconds'].append(emitted - tick)
                        seen_reports.add(id(report))
                    if (len(report['token_ids'][index]) >= output_tokens or
                            (not ignore_eos and token == eos)):
                        manager.deallocate(seq)
                        released.add(seq.seq_id)
                        if on_length_complete is not None:
                            on_length_complete(report['case_ids'][index], len(report['token_ids'][index]))
                        if on_complete is not None:
                            on_complete([report['case_ids'][index]])
                    else:
                        remaining.append((seq, report, index))
                active = remaining
            elif drained:
                break
            else:
                broker.wait_for_work(0.001)
        return reports, step_batches
    finally:
        sync()
        for key, seq in live_sequences.items():
            if key not in released:
                manager.deallocate(seq)
