"""Statistical and unit helpers used by the timing and comparison tools.

Provides p-value correction, outlier removal, confidence intervals, bootstrap
resampling, Welch and Mann-Whitney tests, warmup-stability checks, and derived
metrics such as effective GFLOPs, throughput per GB, and tail ratio.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union


def holm_bonferroni(
    p_values: Union[List[float], Dict[str, float]]
) -> Union[List[float], Dict[str, float]]:
    """Adjust p-values with the Holm-Bonferroni step-down method.

    Args:
        p_values (Union[List[float], Dict[str, float]]): Raw p-values as a
            list, kept in input order, or as a mapping from name to p-value.
            Empty inputs return an empty list or dictionary.

    Returns:
        Union[List[float], Dict[str, float]]: Adjusted p-values in the same
        form and order as the input. Each adjusted value is capped at
        ``1.0`` and never decreases in the sorted raw p-value order.

    Raises:
        TypeError: If ``p_values`` is neither a mapping nor an iterable of
            p-values.
        ValueError: If any p-value is not finite or is outside ``[0, 1]``.

    Examples:
        >>> holm_bonferroni([0.01, 0.02, 0.04])
        [0.03, 0.04, 0.04]
        >>> adjusted = holm_bonferroni({"a": 0.04, "b": 0.01})
        >>> adjusted["a"], adjusted["b"]
        (0.04, 0.02)
    """
    if isinstance(p_values, dict):
        keys = list(p_values.keys())
        raw_values = list(p_values.values())
    else:
        keys = None
        try:
            raw_values = list(p_values)
        except TypeError as exc:
            raise TypeError(
                "p_values must be a mapping or an iterable of p-values."
            ) from exc
    values: List[float] = []
    for value in raw_values:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"p-values must be numeric, got {value!r}.") from exc
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            raise ValueError(
                f"p-values must be finite and in [0, 1], got {value!r}."
            )
        values.append(number)
    count = len(values)
    if count == 0:
        return {} if keys is not None else []
    order = sorted(range(count), key=lambda index: values[index])
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    if keys is not None:
        return {
            key: adjusted[index] for index, key in enumerate(keys)
        }
    return adjusted


# Backward-compatible alias for the former private name.
_holm_bonferroni = holm_bonferroni


def flatten_iter(nested_list: Iterable[Any]) -> Iterator[Any]:
    r"""
    Flattens a nested list into a single flat iterator.

    This function takes a nested list (or tuple, or set) of arbitrary depth and yields
    each item in a flat order.

    Args:
        nested_list (Iterable): A (possibly nested) iterable of items.

    Yields:
        Any: The items contained within the nested iterable, in order.

    Examples:
        >>> list(flatten_iter([[1, 2, [3, 4]], [5, [6, 7]], 8]))
        [1, 2, 3, 4, 5, 6, 7, 8]
    """
    for item in nested_list:
        if isinstance(item, (list, set, tuple)):
            yield from flatten_iter(item)
        else:
            yield item

def remove_outliers(
    data: Sequence[float],
    threshold: float = 3.0,
    method: str = "zscore",
) -> List[float]:
    """Remove outliers from values by z-score or modified z-score.

    Args:
        data (Sequence[float]): Numeric values, such as inference times.
        threshold (float, optional): Absolute score limit. Defaults to ``3.0``.
        method (str, optional): ``"zscore"`` uses the mean and sample standard
            deviation. ``"mad"`` uses the median and median absolute deviation
            with the modified z-score ``0.6745 * (x - median) / MAD``. Defaults
            to ``"zscore"``.

    Returns:
        List: Finite values with ``abs(score) < threshold``. Non-finite values
        (NaN and inf) are excluded first. Returns a copy of ``data`` if it is
        empty, has no finite values, has zero deviation, or all values are
        outliers.

    Raises:
        ValueError: If ``method`` is not ``"zscore"`` or ``"mad"``.

    Note:
        The z-score uses the sample standard deviation (dividing by ``n - 1``)
        when at least two finite values are given. With one finite value, the
        deviation is zero and the value is kept.

    Examples:
        >>> remove_outliers([1.0, 1.0, 1.0, 1.0, 1.0, 10.0], threshold=1.5)
        [1.0, 1.0, 1.0, 1.0, 1.0]
        >>> remove_outliers(
        ...     [1.0, 1.0, 2.0, 2.0, 3.0, 100.0], method="mad"
        ... )
        [1.0, 1.0, 2.0, 2.0, 3.0]
    """
    if method not in ("zscore", "mad"):
        raise ValueError(
            f"method must be 'zscore' or 'mad', got {method!r}."
        )
    if not data:
        return []
    finite_data = [x for x in data if math.isfinite(x)]
    if not finite_data:
        return list(data)

    if method == "mad":
        median = _median(finite_data)
        deviations = [abs(x - median) for x in finite_data]
        mad = _median(deviations)
        if mad == 0:
            return list(finite_data)
        scores = [0.6745 * (x - median) / mad for x in finite_data]
    else:
        mean = sum(finite_data) / len(finite_data)
        n = len(finite_data)
        var = sum((x - mean) ** 2 for x in finite_data) / (n - 1) if n > 1 else 0.0
        std_dev = var ** 0.5
        if std_dev == 0:
            return list(finite_data)
        scores = [(x - mean) / std_dev for x in finite_data]

    filtered_data = [
        x for x, score in zip(finite_data, scores) if abs(score) < threshold
    ]
    return filtered_data if filtered_data else list(finite_data)


def _finite_values(values: Iterable[Any]) -> List[float]:
    return [
        float(x)
        for x in values
        if isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    ]


_T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def mean_confidence_interval(
    values: Iterable[float], confidence: float = 0.95
) -> Tuple[float, float]:
    """Return a two-sided confidence interval for the mean of ``values``.

    Non-finite and non-numeric values are ignored. The interval uses the
    sample standard deviation and ``mean ± t * std / sqrt(n)`` with the exact
    two-tailed Student t critical value for ``n - 1`` degrees of freedom for
    any ``confidence`` between 0 and 1. For ``confidence=0.95`` the critical
    value comes from a precomputed table for small degrees of freedom and from
    inverting the Student t distribution for larger degrees of freedom. Other
    confidence levels are computed by inverting the Student t CDF through the
    regularized incomplete beta function.

    Args:
        values (Iterable[float]): Samples, for example raw latency runs.
        confidence (float, optional): Confidence level between 0 and 1.
            Defaults to ``0.95``.

    Returns:
        Tuple[float, float]: Lower and upper bounds. A single sample returns
        ``(mean, mean)``.

    Raises:
        ValueError: If ``confidence`` is not between 0 and 1, or if no finite
        numeric value is given.

    Examples:
        >>> low, high = mean_confidence_interval([10.0, 11.0, 12.0])
        >>> low < 11.0 < high
        True
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}.")
    samples = _finite_values(values)
    if not samples:
        raise ValueError("Cannot compute a confidence interval without finite values.")
    n = len(samples)
    mean = sum(samples) / n
    if n == 1:
        return mean, mean
    var = sum((x - mean) ** 2 for x in samples) / (n - 1)
    std = var ** 0.5
    df = n - 1
    if confidence == 0.95:
        critical = _t_critical_95(df)
    else:
        critical = _t_critical(df, confidence)
    half_width = critical * std / math.sqrt(n)
    return mean - half_width, mean + half_width


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction for the incomplete beta function."""
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_beta(a: float, b: float, x: float) -> float:
    """Return the regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_critical_95(df: int) -> float:
    """Return the two-sided 95% Student t critical value for ``df``."""
    critical = _T_CRITICAL_95.get(df)
    if critical is not None:
        return critical
    if df <= 0:
        return 1.96
    low, high = 1.0, _T_CRITICAL_95[1]
    for _ in range(100):
        mid = 0.5 * (low + high)
        p_value = _regularized_beta(
            df / 2.0, 0.5, df / (df + mid * mid)
        )
        if p_value > 0.05:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _t_critical(df: int, confidence: float) -> float:
    """Return the exact two-sided Student t critical value for ``df``.

    The two-tailed tail probability of ``t`` is
    ``I_{df / (df + t**2)}(df / 2, 1 / 2)``, so monotonic bisection on ``t``
    inverts the Student t CDF for any confidence level between 0 and 1.
    """
    if df <= 0:
        return 1.96
    target = 1.0 - confidence

    def tail_probability(t_value: float) -> float:
        return _regularized_beta(
            df / 2.0, 0.5, df / (df + t_value * t_value)
        )

    low = 0.0
    high = max(1.0, _T_CRITICAL_95.get(df, 1.96))
    while tail_probability(high) > target and high < 1e12:
        high *= 2.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        if tail_probability(mid) > target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _average_ranks(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start
        while (
            end + 1 < len(values)
            and values[order[end + 1]] == values[order[start]]
        ):
            end += 1
        average = (start + end) / 2.0 + 1.0
        for position in range(start, end + 1):
            ranks[order[position]] = average
        start = end + 1
    return ranks


def mann_whitney_u_test(
    sample_a: Iterable[float],
    sample_b: Iterable[float],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run a two-sided Mann-Whitney U test on two independent samples.

    For small samples with no ties (``n_a <= 20`` and ``n_b <= 20``), the
    two-sided p-value is computed exactly by dynamic programming over rank
    sums. Otherwise the normal approximation with tie and continuity
    correction is used. It compares the distributions of the two samples and
    is a nonparametric alternative to Welch's t-test for skewed latencies.

    Args:
        sample_a (Iterable[float]): First sample, for example raw latency runs
            of model A in milliseconds.
        sample_b (Iterable[float]): Second sample, for example raw latency runs
            of model B in milliseconds.
        alpha (float, optional): Significance level. Must be between 0 and 1.
            Defaults to ``0.05``.

    Returns:
        Dict[str, Any]: Keys ``u`` (smaller U statistic), ``z`` (normal
        approximation statistic), ``p_value`` (two-sided p-value), ``alpha``,
        ``significant`` (``p_value < alpha``), ``method`` (``"exact"`` or
        ``"asymptotic"``), and ``cliffs_delta`` (distribution-free effect size
        in ``[-1, 1]``).

    Raises:
        ValueError: If ``alpha`` is not between 0 and 1, or if either sample
        has no finite values.

    Examples:
        >>> result = mann_whitney_u_test(
        ...     [1.0, 1.1, 0.9, 1.05, 0.95], [2.0, 2.1, 1.9, 2.05, 1.95]
        ... )
        >>> result["significant"]
        True
        >>> result["method"]
        'exact'
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    a = _finite_values(sample_a)
    b = _finite_values(sample_b)
    if not a or not b:
        raise ValueError(
            "Mann-Whitney U test needs at least one finite value per sample."
        )
    n_a, n_b = len(a), len(b)
    combined = a + b
    ranks = _average_ranks(combined)
    rank_sum_a = sum(ranks[:n_a])
    u_a = rank_sum_a - n_a * (n_a + 1) / 2.0
    u_b = n_a * n_b - u_a
    u_stat = min(u_a, u_b)
    n = n_a + n_b
    counts: Dict[float, int] = {}
    for value in combined:
        counts[value] = counts.get(value, 0) + 1
    tie_sum = sum(
        count ** 3 - count for count in counts.values() if count > 1
    )
    variance = n_a * n_b / 12.0 * (
        (n + 1) - tie_sum / (n * (n - 1))
    )
    if variance <= 0.0:
        z_stat = 0.0
        p_value = 1.0
    else:
        diff = u_stat - n_a * n_b / 2.0
        corrected = max(0.0, abs(diff) - 0.5)
        diff = math.copysign(corrected, diff) if diff != 0.0 else 0.0
        z_stat = diff / math.sqrt(variance)
        p_value = math.erfc(abs(z_stat) / math.sqrt(2.0))

    has_ties = any(count > 1 for count in counts.values())
    use_exact = n_a <= 20 and n_b <= 20 and not has_ties
    method = "asymptotic"
    if use_exact:
        method = "exact"
        min_rank_sum = n_a * (n_a + 1) // 2
        max_rank_sum = n_a * (2 * n - n_a + 1) // 2
        max_u = n_a * n_b
        dp = [[0] * (max_rank_sum + 1) for _ in range(n_a + 1)]
        dp[0][0] = 1
        for rank in range(1, n + 1):
            upper_k = min(n_a, rank)
            for chosen in range(upper_k, 0, -1):
                for total in range(max_rank_sum, rank - 1, -1):
                    dp[chosen][total] += dp[chosen - 1][total - rank]
        total_ways = sum(dp[n_a])
        u_obs = int(round(u_stat))
        if total_ways > 0:
            extreme = 0
            for rank_sum, ways in enumerate(dp[n_a]):
                if ways == 0:
                    continue
                u_value = rank_sum - min_rank_sum
                if u_value <= u_obs or u_value >= max_u - u_obs:
                    extreme += ways
            p_value = min(1.0, extreme / total_ways)
        else:
            p_value = 1.0
    cliffs_delta = 2.0 * u_a / (n_a * n_b) - 1.0
    cliffs_delta = max(-1.0, min(1.0, cliffs_delta))
    return {
        "u": u_stat,
        "z": z_stat,
        "p_value": p_value,
        "alpha": alpha,
        "significant": bool(p_value < alpha),
        "method": method,
        "cliffs_delta": float(cliffs_delta),
    }


def _median(values: List[float]) -> float:
    """Return the median of a non-empty list of floats."""
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2 == 1:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _normal_inv_cdf(probability: float) -> float:
    low, high = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (low + high)
        if _normal_cdf(mid) < probability:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def bootstrap_ci(
    values: Iterable[float],
    stat: str = "median",
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: Optional[int] = 42,
    method: str = "percentile",
) -> Dict[str, float]:
    """Compute a deterministic bootstrap confidence interval.

    Non-finite and non-numeric values are ignored. The interval is the
    percentile bootstrap interval by default, or a bias-corrected and
    accelerated (BCa) interval when ``method="bca"``. BCa uses a pure-Python
    jackknife estimate of acceleration to reduce under-coverage on skewed
    latency tails. A local ``random.Random(seed)`` generator makes the result
    reproducible.

    Args:
        values (Iterable[float]): Sample values, for example latency runs in
            milliseconds.
        stat (str, optional): Statistic to bootstrap, ``"median"`` or
            ``"mean"``. Defaults to ``"median"``.
        confidence (float, optional): Confidence level between 0 and 1.
            Defaults to ``0.95``.
        n_resamples (int, optional): Number of bootstrap resamples. Must be
            at least 10. Defaults to ``1000``.
        seed (Optional[int], optional): Seed for the local random generator.
            Defaults to ``42``.
        method (str, optional): ``"percentile"`` or ``"bca"``. Defaults to
            ``"percentile"``.

    Returns:
        Dict[str, float]: Keys ``estimate``, ``low``, ``high``,
        ``half_width``, ``relative_half_width``, ``confidence``, and ``n``.

    Raises:
        ValueError: If ``confidence`` is not between 0 and 1, ``stat`` or
            ``method`` is not supported, ``n_resamples`` is less than 10, or
            fewer than two finite numeric values are given.

    Examples:
        >>> result = bootstrap_ci([1.0, 1.1, 0.9, 1.0], stat="median")
        >>> result["low"] <= result["estimate"] <= result["high"]
        True
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}.")
    if stat not in ("median", "mean"):
        raise ValueError(f"stat must be 'median' or 'mean', got {stat!r}.")
    if method not in ("percentile", "bca"):
        raise ValueError(
            f"method must be 'percentile' or 'bca', got {method!r}."
        )
    if n_resamples < 10:
        raise ValueError(f"n_resamples must be >= 10, got {n_resamples}.")
    samples = _finite_values(values)
    if len(samples) < 2:
        raise ValueError(
            "bootstrap_ci needs at least two finite numeric values."
        )
    count = len(samples)
    if stat == "median":
        estimate = _median(samples)
    else:
        estimate = sum(samples) / count
    if all(value == samples[0] for value in samples):
        return {
            "estimate": estimate,
            "low": estimate,
            "high": estimate,
            "half_width": 0.0,
            "relative_half_width": 0.0,
            "confidence": confidence,
            "n": count,
        }

    rng = random.Random(seed)
    distribution: List[float] = []
    for _ in range(n_resamples):
        resample = rng.choices(samples, k=count)
        if stat == "median":
            distribution.append(_median(resample))
        else:
            distribution.append(sum(resample) / count)
    distribution.sort()

    def quantile(q: float) -> float:
        if len(distribution) == 1:
            return distribution[0]
        position = q * (len(distribution) - 1)
        low_index = int(math.floor(position))
        high_index = int(math.ceil(position))
        weight = position - low_index
        return (
            distribution[low_index] * (1.0 - weight)
            + distribution[high_index] * weight
        )

    alpha = 1.0 - confidence
    if method == "bca":
        less = sum(1 for value in distribution if value < estimate)
        equal = sum(1 for value in distribution if value == estimate)
        prop = (less + 0.5 * equal) / len(distribution)
        prop = min(max(prop, 1.0 / (2.0 * len(distribution))), 1.0 - 1.0 / (2.0 * len(distribution)))
        z0 = _normal_inv_cdf(prop)
        jackknife: List[float] = []
        for index in range(count):
            subset = samples[:index] + samples[index + 1:]
            if stat == "median":
                jackknife.append(_median(subset))
            else:
                jackknife.append(sum(subset) / len(subset))
        jack_mean = sum(jackknife) / len(jackknife)
        # Efron's acceleration uses the jackknife mean minus each replicate.
        deviations_jack = [jack_mean - value for value in jackknife]
        sum_sq = sum(value * value for value in deviations_jack)
        if sum_sq > 0.0:
            acceleration = sum(value ** 3 for value in deviations_jack) / (
                6.0 * (sum_sq ** 1.5)
            )
        else:
            acceleration = 0.0

        def adjusted_quantile(tail_probability: float) -> float:
            z_alpha = _normal_inv_cdf(tail_probability)
            denominator = 1.0 - acceleration * (z0 + z_alpha)
            if denominator <= 1e-12:
                return quantile(tail_probability)
            shifted = z0 + (z0 + z_alpha) / denominator
            return quantile(_normal_cdf(shifted))

        low = adjusted_quantile(alpha / 2.0)
        high = adjusted_quantile(1.0 - alpha / 2.0)
    else:
        low = quantile(alpha / 2.0)
        high = quantile(1.0 - alpha / 2.0)
    low, high = min(low, high), max(low, high)
    half_width = (high - low) / 2.0
    if estimate != 0.0:
        relative_half_width = half_width / abs(estimate)
    elif half_width == 0.0:
        relative_half_width = 0.0
    else:
        relative_half_width = float("inf")
    return {
        "estimate": estimate,
        "low": low,
        "high": high,
        "half_width": half_width,
        "relative_half_width": relative_half_width,
        "confidence": confidence,
        "n": count,
    }


def is_warmup_stable(
    samples: Sequence[float],
    window: int = 5,
    alpha: float = 0.05,
    rel_tol: float = 0.03,
) -> bool:
    """Return True when the latest latency windows look stationary.

    The two most recent windows of length ``window`` are compared with a
    two-sided Mann-Whitney U test, and their medians must be within
    ``rel_tol`` relative change.

    Args:
        samples (Sequence[float]): Observed latency samples in milliseconds.
        window (int, optional): Window size. Must be at least 2. Defaults to
            ``5``.
        alpha (float, optional): Significance level between 0 and 1 for the
            Mann-Whitney U test. Defaults to ``0.05``.
        rel_tol (float, optional): Allowed relative change between window
            medians. Must be non-negative. Defaults to ``0.03``.

    Returns:
        bool: ``True`` if both windows look stationary, otherwise ``False``.

    Raises:
        ValueError: If ``window < 2``, ``alpha`` is not between 0 and 1, or
            ``rel_tol < 0``.

    Examples:
        >>> is_warmup_stable([1.0] * 10)
        True
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    if rel_tol < 0.0:
        raise ValueError(f"rel_tol must be >= 0, got {rel_tol}.")
    samples = _finite_values(samples)
    if len(samples) < 2 * window:
        return False
    prev = list(samples[-2 * window:-window])
    curr = list(samples[-window:])
    test = mann_whitney_u_test(prev, curr, alpha=alpha)
    if test["significant"]:
        return False
    med_prev = _median(prev)
    med_curr = _median(curr)
    relative_change = abs(med_curr - med_prev) / max(abs(med_curr), 1e-12)
    return relative_change <= rel_tol


def welch_t_test(
    sample_a: Iterable[float], sample_b: Iterable[float], alpha: float = 0.05
) -> Dict[str, Any]:
    """Run a two-sided Welch t-test on two independent samples.

    Welch's t-test does not assume equal variances. The p-value uses the
    Student t distribution with Welch-Satterthwaite degrees of freedom.

    Args:
        sample_a (Iterable[float]): First sample, for example raw latency runs
            of model A in milliseconds.
        sample_b (Iterable[float]): Second sample, for example raw latency runs
            of model B in milliseconds.
        alpha (float, optional): Significance level. Must be between 0 and 1.
            Defaults to ``0.05``.

    Returns:
        Dict[str, Any]: Keys ``t`` (t statistic), ``df`` (degrees of
        freedom), ``p_value`` (two-sided p-value), ``alpha``, and
        ``significant`` (``p_value < alpha``).

    Raises:
        ValueError: If ``alpha`` is not between 0 and 1, or if either sample
        has fewer than two finite values.

    Examples:
        >>> result = welch_t_test([1.0, 1.1, 0.9], [2.0, 2.1, 1.9])
        >>> result["significant"]
        True
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    a = _finite_values(sample_a)
    b = _finite_values(sample_b)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Welch t-test needs at least two finite values per sample.")
    n_a, n_b = len(a), len(b)
    mean_a = sum(a) / n_a
    mean_b = sum(b) / n_b
    var_a = sum((x - mean_a) ** 2 for x in a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / (n_b - 1)
    se_sq = var_a / n_a + var_b / n_b
    if se_sq == 0.0:
        if mean_a == mean_b:
            t_stat, df, p_value = 0.0, float(n_a + n_b - 2), 1.0
        else:
            t_stat, df, p_value = math.copysign(float("inf"), mean_a - mean_b), float(n_a + n_b - 2), 0.0
    else:
        t_stat = (mean_a - mean_b) / math.sqrt(se_sq)
        denom = ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
        df = (se_sq ** 2) / denom if denom > 0 else float(n_a + n_b - 2)
        p_value = _regularized_beta(df / 2.0, 0.5, df / (df + t_stat * t_stat))
    return {
        "t": t_stat,
        "df": df,
        "p_value": p_value,
        "alpha": alpha,
        "significant": bool(p_value < alpha),
    }


def effective_gflops(flops: float, latency_ms: float) -> float:
    """Return effective throughput in GFLOP/s from FLOPs and latency.

    Args:
        flops (float): FLOPs for one forward pass.
        latency_ms (float): Mean latency for one forward pass in milliseconds.

    Returns:
        float: ``flops / (latency_ms / 1000) / 1e9``. Returns ``float('inf')``
        when ``latency_ms`` is zero and ``flops`` is positive, or ``0.0`` when
        both are zero.

    Raises:
        ValueError: If ``flops`` or ``latency_ms`` is negative.

    Examples:
        >>> effective_gflops(1e9, 1000.0)
        1.0
    """
    if flops < 0 or latency_ms < 0:
        raise ValueError("flops and latency_ms must be >= 0.")
    if latency_ms == 0:
        return float("inf") if flops > 0 else 0.0
    return flops / (latency_ms / 1000.0) / 1e9


def throughput_per_gb(throughput: float, gpu_mem_bytes: float) -> float:
    """Return sample throughput per decimal GB of GPU memory.

    Args:
        throughput (float): Throughput in samples per second.
        gpu_mem_bytes (float): GPU memory use in bytes. One GB is ``1e9``
            bytes (decimal SI), not GiB. Display columns for ``gpu_mem`` and
            ``size`` use IEC binary units (KiB, MiB, GiB); this metric keeps
            decimal GB and is labeled ``GB, SI`` in tables.

    Returns:
        float: ``throughput / (gpu_mem_bytes / 1e9)`` in samples per second
        per GB.

    Raises:
        ValueError: If ``throughput`` is negative or ``gpu_mem_bytes`` is not
        positive.

    Examples:
        >>> throughput_per_gb(1000.0, 1e9)
        1000.0
    """
    if throughput < 0:
        raise ValueError("throughput must be >= 0.")
    if gpu_mem_bytes <= 0:
        raise ValueError("gpu_mem_bytes must be > 0.")
    return throughput / (gpu_mem_bytes / 1e9)


def tail_ratio(p99_ms: float, p50_ms: float) -> float:
    """Return the latency tail ratio ``p99 / p50``.

    Args:
        p99_ms (float): 99th percentile latency in milliseconds.
        p50_ms (float): Median (50th percentile) latency in milliseconds.

    Returns:
        float: ``p99_ms / p50_ms``. Returns ``float('inf')`` when ``p50_ms``
        is zero and ``p99_ms`` is positive, or ``0.0`` when both are zero.

    Raises:
        ValueError: If either value is negative.

    Examples:
        >>> tail_ratio(2.0, 1.0)
        2.0
    """
    if p99_ms < 0 or p50_ms < 0:
        raise ValueError("p99_ms and p50_ms must be >= 0.")
    if p50_ms == 0:
        return float("inf") if p99_ms > 0 else 0.0
    return p99_ms / p50_ms
