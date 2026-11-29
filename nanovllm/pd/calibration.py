"""Completion-ordered UAC for capped serving lengths; no GPU dependencies."""
from collections import deque
import math


class CompletionCalibrator:
    def __init__(self, alpha=0.1, window=500):
        if not math.isfinite(alpha) or not 0 < alpha < 1 or type(window) is not int or window < 1:
            raise ValueError('Invalid calibration configuration')
        self.alpha = alpha
        self.scores = deque(maxlen=window)
        self.pending = {}
        self.seen = set()
        self.events = []

    def estimate(self, request_id, predicted, output_cap):
        if request_id in self.seen:
            raise ValueError('Duplicate estimate')
        if type(predicted) is not int or predicted < 0 or type(output_cap) is not int or output_cap < 1:
            raise ValueError('Expected nonnegative integer prediction and positive output cap')
        n = len(self.scores)
        rank = math.ceil((n + 1) * (1 - self.alpha))
        correction = None if rank > n else sorted(self.scores)[rank - 1]
        upper = output_cap if correction is None else min(output_cap, max(1, predicted + correction))
        result = dict(predicted=predicted, upper=upper, correction=correction,
                      samples=n, cold_start=correction is None, output_cap=output_cap)
        self.pending[request_id] = result
        self.seen.add(request_id)
        self.events.append(dict(kind='estimate', id=request_id, **result))
        return dict(result)

    def complete(self, request_id, actual):
        if request_id not in self.pending:
            raise ValueError('Unknown or duplicate completion')
        estimate = self.pending[request_id]
        if type(actual) is not int or not 1 <= actual <= estimate['output_cap']:
            raise ValueError('Completion exceeds configured output cap')
        # Calibrates executed, capped lengths; not an uncensored natural-EOS estimate.
        score = max(0, actual - estimate['predicted'])
        self.scores.append(score)
        del self.pending[request_id]
        self.events.append(dict(kind='complete', id=request_id, actual=actual,
                                score=score, covered=actual <= estimate['upper']))

    def snapshot(self):
        return dict(alpha=self.alpha, window=self.scores.maxlen, samples=len(self.scores),
                    pending=len(self.pending), scores=list(self.scores), events=list(self.events))
