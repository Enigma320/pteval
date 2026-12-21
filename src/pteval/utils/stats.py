from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Iterable, Iterator, List, Tuple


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

def remove_outliers(data: list, threshold: float = 3) -> List:
    """Remove outliers from values by z-score.

    Args:
        data (list): Numeric values, such as inference times.
        threshold (float, optional): Absolute z-score limit. Defaults to ``3``.

    Returns:
        List: Finite values with ``abs(z) < threshold``. Non-finite values
        (NaN and inf) are excluded first. Returns a copy of ``data`` if it is
        empty, has no finite values, has zero deviation, or all values are
        outliers.

    Note:
        The z-score uses the sample standard deviation (dividing by ``n - 1``)
        when at least two finite values are given. With one finite value, the
        deviation is zero and the value is kept.
    """
    if not data:
        return []
    finite_data = [x for x in data if math.isfinite(x)]
    if not finite_data:
        return list(data)

    mean = sum(finite_data)/len(finite_data)
    n = len(finite_data)
    var = sum((x-mean)**2 for x in finite_data)/(n-1) if n > 1 else 0.0
    std_dev = var**0.5

    if std_dev == 0: # if there is no outliers
        return list(finite_data)

    z_scores = [(x - mean) / std_dev for x in finite_data]
    filtered_data = [x for x, z in zip(finite_data, z_scores) if abs(z) < threshold]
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
    sample standard deviation and ``mean ± t * std / sqrt(n)``. For
    ``confidence=0.95`` the Student t critical value comes from a table for
    small degrees of freedom and a normal approximation above 30 degrees of
    freedom. Other confidence levels use a normal approximation.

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
        critical = _T_CRITICAL_95.get(df, 1.96)
    else:
        critical = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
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
    """
    if p99_ms < 0 or p50_ms < 0:
        raise ValueError("p99_ms and p50_ms must be >= 0.")
    if p50_ms == 0:
        return float("inf") if p99_ms > 0 else 0.0
    return p99_ms / p50_ms
