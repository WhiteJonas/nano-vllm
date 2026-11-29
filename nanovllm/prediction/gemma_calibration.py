"""Frozen one-sided calibration for numeric predictions plus explicit fallback."""
import math
import re


def resolve_point(text, fallback):
    if type(fallback) is not int or fallback < 0:
        raise ValueError('fallback must be a nonnegative token count')
    clean = text.strip()
    valid = bool(re.fullmatch(r'[0-9]{1,9}', clean))
    return dict(point=int(clean) if valid else fallback, fallback_used=not valid, raw_text=text)


def fit_correction(points, actuals, alpha=0.1):
    if not 0 < alpha < 1 or not points or len(points) != len(actuals):
        raise ValueError('invalid calibration inputs')
    if any(type(x) is not int or x < 0 for x in list(points)+list(actuals)):
        raise ValueError('calibration lengths must be nonnegative integers')
    rank = math.ceil((len(points)+1)*(1-alpha))
    if rank > len(points):
        raise ValueError('insufficient calibration samples for finite bound')
    scores = sorted(max(0, actual-point) for point, actual in zip(points, actuals))
    return dict(alpha=alpha, n=len(points), rank=rank, correction=scores[rank-1])


def apply_correction(point, calibration):
    q = calibration['correction']
    if type(point) is not int or point < 0 or type(q) is not int or q < 0:
        raise ValueError('invalid point or correction')
    return point+q
