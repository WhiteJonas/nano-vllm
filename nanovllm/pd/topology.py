"""Eight-GPU topology and deterministic offline input routing."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PDTopology:
    tp_size: int = 1

    def __post_init__(self):
        if self.tp_size not in (1, 4):
            raise ValueError('Supported TP sizes are 1 and 4')

    @property
    def prefill_instances(self):
        return 4 // self.tp_size

    @property
    def total_instances(self):
        return 8 // self.tp_size

    @property
    def leaders(self):
        return list(range(0, 8, self.tp_size))

    @property
    def groups(self):
        return [list(range(start, start + self.tp_size)) for start in self.leaders]

    def leader(self, rank):
        if not 0 <= rank < 8:
            raise ValueError('Rank must be within [0, 8)')
        return rank - rank % self.tp_size


def partition_batches(batches, instance, instances):
    """Yield globally identified batches assigned once to this instance."""
    if instances < 1 or not 0 <= instance < instances:
        raise ValueError('Invalid routing instance')
    for index in range(instance, len(batches), instances):
        yield index, batches[index]


def prompt_class(tokens, threshold=256):
    """The boundary belongs to LONG: short < threshold, long >= threshold."""
    if threshold <= 0 or tokens <= 0:
        raise ValueError('Prompt length and threshold must be positive')
    return 'short' if tokens < threshold else 'long'


def build_batches(cases, batch_size, threshold=None):
    """Classify before batching so a long request cannot enter a short batch."""
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    queues = [cases]
    if threshold is not None:
        queues = [[], []]
        for case in cases:
            category = prompt_class(len(case['prompt_token_ids']), threshold)
            queues[0 if category == 'short' else 1].append(case)
    return [queue[i:i + batch_size] for queue in queues
            for i in range(0, len(queue), batch_size)]


def partition_length_batches(batches, instance, threshold=256):
    """Fixed P0/P1 short pool, P2/P3 long pool; round-robin within each pool."""
    if not 0 <= instance < 4:
        raise ValueError('Length routing requires four P instances')
    counters = {'short': 0, 'long': 0}
    for index, batch in enumerate(batches):
        categories = {prompt_class(len(c['prompt_token_ids']), threshold) for c in batch}
        if len(categories) != 1:
            raise ValueError('Length-routed batches must be nonempty and homogeneous')
        category = categories.pop()
        owner = (0 if category == 'short' else 2) + counters[category] % 2
        counters[category] += 1
        if owner == instance:
            yield index, batch


def partition_short_requests(cases, instance, threshold=256):
    """Route individual arrivals to P0/P1 before their local wait-window batching."""
    if instance not in (0, 1):
        raise ValueError('Only P0/P1 own short-request queues')
    short = [case for case in cases if prompt_class(len(case['prompt_token_ids']), threshold) == 'short']
    return short[instance::2]


def partition_long_requests(cases, instance, threshold=256):
    """One request per long P; each keeps it until all prefill chunks finish."""
    if instance not in (2, 3):
        raise ValueError('Only P2/P3 own long-request queues')
    long = [case for case in cases if prompt_class(len(case['prompt_token_ids']), threshold) == 'long']
    for index in range(instance - 2, len(long), 2):
        yield f'long-{index}', [long[index]]


def collect_outputs(reports):
    """Merge independently completed instances; never silently lose duplicates."""
    outputs = {}
    for report in reports:
        for batch in report['batches']:
            if len(batch['case_ids']) != len(batch['token_ids']):
                raise ValueError('Output count does not match request count')
            for case_id, tokens in zip(batch['case_ids'], batch['token_ids']):
                if case_id in outputs:
                    raise ValueError(f'Duplicate completed request: {case_id}')
                outputs[case_id] = tokens
    return outputs
