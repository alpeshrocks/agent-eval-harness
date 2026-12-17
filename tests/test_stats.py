import math

import pytest

from agent_evals.stats import (
    Interval,
    bootstrap_mean,
    bootstrap_statistic,
    cohen_kappa,
    mcnemar_exact,
    newcombe_delta,
    paired_bootstrap_delta,
    percentile,
    wilson_interval,
)


def test_wilson_matches_reference_values() -> None:
    # Reference: Newcombe (1998), 81 successes of 263.
    interval = wilson_interval(81, 263)
    assert interval.mean == pytest.approx(0.30798, abs=1e-5)
    assert interval.ci_low == pytest.approx(0.2553, abs=5e-4)
    assert interval.ci_high == pytest.approx(0.3662, abs=5e-4)


def test_wilson_edges_stay_inside_the_unit_interval() -> None:
    zero = wilson_interval(0, 20)
    assert zero.ci_low == 0.0
    assert 0.0 < zero.ci_high < 0.2
    full = wilson_interval(20, 20)
    assert full.ci_high == 1.0
    assert 0.8 < full.ci_low < 1.0
    assert wilson_interval(0, 0) == Interval(0.0, 0.0, 0.0, 0)
    with pytest.raises(ValueError, match="between 0 and n"):
        wilson_interval(5, 4)


@pytest.mark.parametrize(("successes", "n"), [(k, n) for n in (1, 7, 40) for k in range(n + 1)])
def test_wilson_contains_the_point_estimate(successes: int, n: int) -> None:
    interval = wilson_interval(successes, n)
    assert 0.0 <= interval.ci_low <= interval.mean <= interval.ci_high <= 1.0


def test_percentile_interpolates_like_numpy() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 4.0
    assert percentile(values, 90) == pytest.approx(3.7)
    assert percentile([], 50) == 0.0
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile(values, 101)


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    values = [float(i % 7) for i in range(60)]
    first = bootstrap_mean(values, seed=11)
    again = bootstrap_mean(values, seed=11)
    other = bootstrap_mean(values, seed=12)
    assert first == again
    assert (first.ci_low, first.ci_high) != (other.ci_low, other.ci_high)
    assert first.ci_low < first.mean < first.ci_high
    assert first.n == 60


def test_bootstrap_degenerate_inputs() -> None:
    assert bootstrap_mean([], seed=0) == Interval(0.0, 0.0, 0.0, 0)
    assert bootstrap_mean([3.0], seed=0) == Interval(3.0, 3.0, 3.0, 1)
    assert bootstrap_mean([2.0, 2.0, 2.0], seed=0) == Interval(2.0, 2.0, 2.0, 3)


def test_bootstrap_statistic_drops_undefined_resamples() -> None:
    wins = [1, 0, 0, 0]

    def ratio(indices: list[int]) -> float | None:  # type: ignore[override]
        total = sum(wins[i] for i in indices)
        return 1.0 / total if total else None

    bounds = bootstrap_statistic(len(wins), ratio, seed=3)  # type: ignore[arg-type]
    assert bounds is not None
    assert bounds[0] <= bounds[1]
    assert bootstrap_statistic(0, lambda _: 1.0, seed=0) is None
    assert bootstrap_statistic(4, lambda _: None, seed=0) is None


def test_paired_bootstrap_detects_a_consistent_shift() -> None:
    a = [0.2, 0.4, 0.6, 0.8, 0.5, 0.3, 0.7, 0.1]
    b = [x + 0.1 + (0.01 * i) for i, x in enumerate(a)]
    interval = paired_bootstrap_delta(a, b, seed=0)
    assert interval.ci_low > 0
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_delta([1.0], [1.0, 2.0], seed=0)


def test_newcombe_interval_for_difference_of_proportions() -> None:
    a = wilson_interval(56, 70)
    b = wilson_interval(48, 80)
    delta = newcombe_delta(a, b)
    # Newcombe (1998) method 10 worked example: difference 0.2, interval 0.0524 to 0.3339.
    assert delta.mean == pytest.approx(-0.2)
    assert delta.ci_low == pytest.approx(-0.3339, abs=1e-3)
    assert delta.ci_high == pytest.approx(-0.0524, abs=1e-3)


def test_mcnemar_exact() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 * 0.5**6)
    assert mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 2**10)


def test_cohen_kappa() -> None:
    a = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    b = [True] * 20 + [True] * 5 + [False] * 10 + [False] * 15
    # Classic 2x2 example: observed agreement 0.7, expected 0.5, kappa 0.4.
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa([True, False], [True, False]) == 1.0
    assert cohen_kappa([True, True], [True, True]) == 1.0
    assert cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)
    assert math.isclose(cohen_kappa([True, True], [True, False]), 0.0)
    with pytest.raises(ValueError, match="zero items"):
        cohen_kappa([], [])
