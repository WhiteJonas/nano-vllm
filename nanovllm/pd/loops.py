"""Independent stage loops; D has no access to P's input iterable.

Transport callbacks are collective within each stage's TP group. A completed
process_batch on D means generation and page reclamation have both finished.
"""


def run_prefill_loop(batches, process_batch, finish):
    completed = 0
    for index, batch in enumerate(batches):
        process_batch(index, batch)
        completed += 1
    finish({'kind': 'end', 'batches': completed})
    return completed


def run_decode_loop(receive, process_batch, acknowledge_end):
    completed = 0
    seen = set()
    while True:
        message = receive()
        if not isinstance(message, dict):
            raise ValueError('Invalid PD control message')
        if message.get('kind') == 'end':
            if message.get('batches') != completed:
                raise ValueError('End-of-input batch count mismatch')
            acknowledge_end({'kind': 'drained', 'batches': completed})
            return completed
        if message.get('kind') != 'batch' or message.get('index') != completed:
            raise ValueError('Unknown or out-of-order PD message')
        requests = message.get('requests')
        if not isinstance(requests, list) or not requests:
            raise ValueError('Missing requests in PD handoff')
        ids = [request['id'] for request in requests]
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError('Duplicate request in PD handoff')
        process_batch(message)
        seen.update(ids)
        completed += 1
