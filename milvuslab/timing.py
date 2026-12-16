"""Paired wall-clock timing: the arms of a comparison are timed next to each other, round after round."""

import time

import numpy as np


def paired_times(arms: dict, rounds: int) -> dict:
    """Runs every arm once per round, in an order that rotates each round; returns {arm: [seconds per round]}.

    A ratio between two arms is taken round by round and then the median over rounds (`ratio`), so a slow minute
    on a shared core hits both arms of a ratio.
    """
    names = list(arms)
    times = {name: [] for name in names}
    for round_no in range(rounds):
        shift = round_no % len(names)
        for name in names[shift:] + names[:shift]:
            start = time.perf_counter()
            arms[name]()
            times[name].append(time.perf_counter() - start)
    return times


def ratio(numerator, denominator) -> float:
    """Median over rounds of the round-by-round ratio of two arms' times."""
    return float(np.median(np.asarray(numerator) / np.asarray(denominator)))


def median(values) -> float:
    return float(np.median(values))
