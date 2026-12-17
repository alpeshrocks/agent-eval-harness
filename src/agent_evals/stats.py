"""Interval estimates used by the summary and by run comparison.

Pure standard library on purpose: the harness is a dependency of seven other
repositories, and a numerical stack would be its heaviest requirement by far.
Every resampling routine takes an explicit seed so that a summary is a pure
function of the stored results.
"""

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054
BOOTSTRAP_RESAMPLES = 2000


@dataclass(frozen=True)
class Interval:
    mean: float
    ci_low: float
    ci_high: float
    n: int


def wilson_interval(successes: int, n: int, z: float = Z_95) -> Interval:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves at 0 and 1, which is exactly where a no-op baseline and an oracle sit.
    """
    if n <= 0:
        return Interval(0.0, 0.0, 0.0, 0)
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n, got {successes} of {n}")
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(p, low, high, n)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (the same definition as NumPy's default)."""
    if not values:
        return 0.0
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile must be between 0 and 100, got {q}")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def bootstrap_mean(
    values: Sequence[float], *, seed: int, resamples: int = BOOTSTRAP_RESAMPLES
) -> Interval:
    """Percentile bootstrap interval for the mean of ``values``."""
    n = len(values)
    if n == 0:
        return Interval(0.0, 0.0, 0.0, 0)
    mean = _mean(values)
    if n == 1 or min(values) == max(values):
        return Interval(mean, mean, mean, n)
    rng = random.Random(seed)  # noqa: S311 - statistical resampling, not cryptography
    data = list(values)
    means = [math.fsum(rng.choices(data, k=n)) / n for _ in range(resamples)]
    return Interval(mean, percentile(means, 2.5), percentile(means, 97.5), n)


def bootstrap_statistic(
    n_items: int,
    statistic: Callable[[Sequence[int]], float | None],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float] | None:
    """Percentile bootstrap for an arbitrary statistic of resampled indices.

    ``statistic`` receives a list of indices drawn with replacement and may
    return ``None`` when it is undefined for that resample (a ratio with a zero
    denominator, for example); such resamples are dropped. Returns ``None`` when
    fewer than half of the resamples were defined, because an interval built
    from the survivors would be badly biased.
    """
    if n_items == 0:
        return None
    rng = random.Random(seed)  # noqa: S311 - statistical resampling, not cryptography
    population = range(n_items)
    estimates: list[float] = []
    for _ in range(resamples):
        value = statistic(rng.choices(population, k=n_items))
        if value is not None:
            estimates.append(value)
    if len(estimates) < resamples / 2:
        return None
    return percentile(estimates, 2.5), percentile(estimates, 97.5)


def paired_bootstrap_delta(
    a: Sequence[float], b: Sequence[float], *, seed: int, resamples: int = BOOTSTRAP_RESAMPLES
) -> Interval:
    """Interval for ``mean(b) - mean(a)`` when ``a[i]`` and ``b[i]`` share a unit.

    Used by ``evals diff`` with one pair per task, which removes between-task
    variance from the comparison and respects the fact that trials of one task
    are not independent.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    return bootstrap_mean(
        [y - x for x, y in zip(a, b, strict=True)], seed=seed, resamples=resamples
    )


def newcombe_delta(a: Interval, b: Interval) -> Interval:
    """Newcombe's hybrid-score interval for ``b - a``, two independent proportions.

    Built from the two Wilson intervals, so it inherits their good behaviour
    near 0 and 1.
    """
    delta = b.mean - a.mean
    low = delta - math.sqrt((b.mean - b.ci_low) ** 2 + (a.ci_high - a.mean) ** 2)
    high = delta + math.sqrt((b.ci_high - b.mean) ** 2 + (a.mean - a.ci_low) ** 2)
    return Interval(delta, low, high, min(a.n, b.n))


def mcnemar_exact(b_only: int, a_only: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = float(sum(math.comb(n, i) for i in range(k + 1))) / float(2**n)
    return min(1.0, 2.0 * tail)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters.

    Returns 1.0 when both raters agree on every item even if only one class is
    present, where the textbook formula is 0/0.
    """
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        raise ValueError("cannot compute kappa for zero items")
    observed = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    pa = sum(a) / n
    pb = sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return float((observed - expected) / (1 - expected))
