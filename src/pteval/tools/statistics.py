"""Statistical comparison of models with significance tests.

Times several models on the same input and compares each one with the baseline
using Welch's t-test or the Mann-Whitney U test, with Holm-Bonferroni
correction and effect sizes. Supports adaptive warmup and bootstrap stopping.

Key entry points: :func:`compare_models`.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from ..utils import (
    _holm_bonferroni,
    bootstrap_ci,
    fancy_printer,
    input_handler,
    mann_whitney_u_test,
    mean_confidence_interval,
    model_handler,
    welch_t_test,
)
from .config import auto_update_defaults, tools_cfg
from .timing import get_inference_time


@auto_update_defaults
def compare_models(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor],
    device: Union[str, torch.device] = "cpu",
    alpha: float = 0.05,
    frequency: int = 25,
    skip_first: int = 3,
    skip_last: int = 2,
    precision: int = tools_cfg.precision,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    fancy_print: bool = tools_cfg.fancy_print,
    offload_per_iter: bool = False,
    primary_test: str = "welch",
    adaptive: bool = False,
    tol: float = 0.01,
    min_runs: int = 15,
    max_runs: int = 500,
    **kwargs: Any,
) -> Dict[str, Any]:
    r"""Compare latency of two or more models with confidence intervals and tests.

    This function measures raw post-warmup latency runs for every model on the
    same device. It reports the mean, sample standard deviation, and 95%
    confidence interval for each model. For each pair it runs a two-sided
    Welch t-test and a two-sided Mann-Whitney U test. It reports both raw
    p-values, the Holm-Bonferroni adjusted p-values across all testable
    pairs, and whether the difference is significant at level ``alpha``
    before and after adjustment. Each pair also reports effect sizes
    (Cohen's d and Hedges' g) and the relative speedup in percent. Outlier
    filtering is disabled so the tests use all post-warmup runs. Model mode
    and device are restored.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            Two or more models, as a list or a dictionary of named models.
        inputs (Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor]):
            Inputs for the models, same forms as :func:`get_inference_time`.
        device (Union[str, torch.device], optional): Device for timing.
            Defaults to ``'cpu'``.
        alpha (float, optional): Significance level between 0 and 1.
            Defaults to ``0.05``.
        frequency (int, optional): Number of inference runs per model.
            Defaults to ``25``.
        skip_first (int, optional): Initial runs skipped as warmup. Defaults
            to ``3``.
        skip_last (int, optional): Final runs skipped. Defaults to ``2``.
        precision (int, optional): Decimal places for printed values. Defaults
            to ``tools_cfg.precision``.
        use_amp (bool, optional): If ``True``, time forward passes inside
            ``torch.autocast``. Defaults to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. Defaults to
            ``None``.
        offload_per_iter (bool, optional): If ``True`` and CUDA is used with
            two or more models, move each model to CPU and clear the CUDA
            cache after every iteration. Defaults to ``False`` so all models
            stay on the device and latency and p-values are not distorted by
            per-iteration offloading.
        fancy_print (bool, optional): If ``True``, print a summary table.
            Defaults to ``tools_cfg.fancy_print``.
        primary_test (str, optional): ``"welch"`` or ``"mann_whitney"``;
            selects which adjusted test decides ``faster``. Defaults to
            ``"welch"``.
        adaptive (bool, optional): If ``True``, use adaptive timing from
            :func:`get_inference_time`. Defaults to ``False``.
        tol (float, optional): Adaptive relative CI half-width target. Defaults
            to ``0.01``.
        min_runs (int, optional): Minimum adaptive steady-state runs. Defaults
            to ``15``.
        max_runs (int, optional): Maximum adaptive steady-state runs. Defaults
            to ``500``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, Any]: Keys ``models``, ``pairs``, ``confidence``, ``alpha``,
        and ``primary_test``. ``models`` maps each model name to ``mean_ms``,
        ``std_ms``, ``ci95_low_ms``, ``ci95_high_ms``, ``median_ms``,
        ``iqr_ms``, ``p50_ms``, ``p95_ms``, ``p99_ms``,
        ``bootstrap_ci_low_ms``, ``bootstrap_ci_high_ms``, ``runs``, and
        ``status``. ``pairs`` maps ``"A vs B"`` to ``model_a``, ``model_b``,
        ``mean_diff_ms`` (A minus B), ``median_diff_ms`` (A minus B), ``t``,
        ``df``, ``p_value``, ``p_value_adj`` (Holm-Bonferroni),
        ``significant`` (unadjusted), ``significant_adj`` (adjusted),
        ``p_value_mann_whitney``, ``p_value_mann_whitney_adj``
        (Holm-Bonferroni), ``significant_mann_whitney`` (unadjusted),
        ``significant_mann_whitney_adj`` (adjusted), ``cohens_d``,
        ``hedges_g``, ``cliffs_delta`` (Mann-Whitney effect size),
        ``speedup_pct`` (positive mean latency reduction of the faster model
        over the slower model in percent), ``median_speedup_pct`` (the same
        for the medians), ``faster``, and ``status``. ``faster`` names the
        faster model when the test selected by ``primary_test`` is
        significant after adjustment. It is ``None`` otherwise. For
        ``primary_test="mann_whitney"``, a zero median difference is broken
        with ``cliffs_delta`` (negative selects ``model_a``, positive selects
        ``model_b``, and zero gives ``None``). For ``primary_test="welch"``,
        a zero mean difference gives ``None``. Pairs with an unavailable
        model have ``status`` set to the error tag.

    Raises:
        ValueError: If ``alpha`` is not between 0 and 1, if fewer than two
            models are given, or if timing arguments are invalid.

    Examples:
        >>> out = compare_models(
        ...     [nn.Linear(4, 2), nn.Linear(4, 8)], torch.randn(4, 4),
        ...     device="cpu", frequency=8, skip_first=2, skip_last=1,
        ...     fancy_print=False,
        ... )
        >>> "model_1 vs model_2" in out["pairs"]
        True
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    if primary_test not in ("welch", "mann_whitney"):
        raise ValueError(
            f"primary_test must be 'welch' or 'mann_whitney', got {primary_test!r}."
        )
    if not adaptive:
        retained_runs = frequency - skip_first - skip_last
        if retained_runs < 2:
            raise ValueError(
                "compare_models needs at least two post-warmup runs per model; "
                f"frequency - skip_first - skip_last = {retained_runs}."
            )

    handle_args = kwargs.get("handle_args", tools_cfg.handle_args)
    if handle_args:
        norm_models = model_handler(models)
        norm_inputs = input_handler(
            norm_models, inputs, kwargs.get("auto_unpacking", tools_cfg.auto_unpacking)
        )
    else:
        norm_models = models
        norm_inputs = inputs

    model_names = list(norm_models.keys())
    if len(model_names) < 2:
        raise ValueError("compare_models needs at least two models to compare.")

    call_kwargs = dict(kwargs)
    call_kwargs["handle_args"] = False
    call_kwargs["auto_unpacking"] = False
    raw_runs = get_inference_time(
        norm_models,
        norm_inputs,
        device=device,
        fancy_print=False,
        frequency=frequency,
        skip_first=skip_first,
        skip_last=skip_last,
        precision=precision,
        z_scores_t=float("inf"),
        return_raw_nums=True,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        offload_per_iter=offload_per_iter,
        adaptive=adaptive,
        tol=tol,
        min_runs=min_runs,
        max_runs=max_runs,
        **call_kwargs,
    )

    def _percentile_value(sorted_values: List[float], percentile: float) -> float:
        if len(sorted_values) == 1:
            return sorted_values[0]
        rank = (len(sorted_values) - 1) * (percentile / 100.0)
        low = int(rank)
        high = min(low + 1, len(sorted_values) - 1)
        weight = rank - low
        return sorted_values[low] + (
            sorted_values[high] - sorted_values[low]
        ) * weight

    summaries: Dict[str, Dict[str, Any]] = {}
    for name in model_names:
        runs = raw_runs.get(name)
        if isinstance(runs, list) and runs:
            mean_ms = sum(runs) / len(runs)
            if len(runs) > 1:
                var = sum((x - mean_ms) ** 2 for x in runs) / (len(runs) - 1)
            else:
                var = 0.0
            ci_low, ci_high = mean_confidence_interval(runs, 0.95)
            ordered = sorted(runs)
            median_ms = _percentile_value(ordered, 50)
            iqr_ms = _percentile_value(ordered, 75) - _percentile_value(
                ordered, 25
            )
            try:
                bootstrap = bootstrap_ci(
                    runs, stat="median", confidence=0.95, seed=42
                )
                bootstrap_low = bootstrap["low"]
                bootstrap_high = bootstrap["high"]
            except ValueError:
                bootstrap_low = None
                bootstrap_high = None
            summaries[name] = {
                "mean_ms": mean_ms,
                "std_ms": var ** 0.5,
                "ci95_low_ms": ci_low,
                "ci95_high_ms": ci_high,
                "median_ms": median_ms,
                "iqr_ms": iqr_ms,
                "p50_ms": median_ms,
                "p95_ms": _percentile_value(ordered, 95),
                "p99_ms": _percentile_value(ordered, 99),
                "bootstrap_ci_low_ms": bootstrap_low,
                "bootstrap_ci_high_ms": bootstrap_high,
                "runs": len(runs),
                "status": "ok",
            }
        else:
            status = runs if isinstance(runs, str) else "ERROR"
            summaries[name] = {
                "mean_ms": None,
                "std_ms": None,
                "ci95_low_ms": None,
                "ci95_high_ms": None,
                "median_ms": None,
                "iqr_ms": None,
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
                "bootstrap_ci_low_ms": None,
                "bootstrap_ci_high_ms": None,
                "runs": 0,
                "status": status,
            }

    pairs: Dict[str, Dict[str, Any]] = {}
    for name_a, name_b in combinations(model_names, 2):
        pair_key = f"{name_a} vs {name_b}"
        summary_a = summaries[name_a]
        summary_b = summaries[name_b]
        if summary_a["status"] != "ok" or summary_b["status"] != "ok":
            pairs[pair_key] = {
                "model_a": name_a,
                "model_b": name_b,
                "status": (
                    summary_a["status"]
                    if summary_a["status"] != "ok"
                    else summary_b["status"]
                ),
            }
            continue
        test = welch_t_test(raw_runs[name_a], raw_runs[name_b], alpha=alpha)
        mw_test = mann_whitney_u_test(
            raw_runs[name_a], raw_runs[name_b], alpha=alpha
        )
        runs_a = raw_runs[name_a]
        runs_b = raw_runs[name_b]
        n_a = len(runs_a)
        n_b = len(runs_b)
        mean_a = summary_a["mean_ms"]
        mean_b = summary_b["mean_ms"]
        mean_diff = mean_a - mean_b
        pooled_df = n_a + n_b - 2
        if pooled_df > 0:
            pooled_var = (
                (n_a - 1) * summary_a["std_ms"] ** 2
                + (n_b - 1) * summary_b["std_ms"] ** 2
            ) / pooled_df
        else:
            pooled_var = 0.0
        pooled_std = pooled_var ** 0.5
        if pooled_std > 0:
            cohens_d = mean_diff / pooled_std
        elif mean_diff == 0:
            cohens_d = 0.0
        else:
            cohens_d = math.copysign(float("inf"), mean_diff)
        correction_denom = 4.0 * (n_a + n_b) - 9.0
        correction = (
            1.0 - 3.0 / correction_denom if correction_denom > 0 else 1.0
        )
        hedges_g = cohens_d * correction
        fast_mean = min(mean_a, mean_b)
        slow_mean = max(mean_a, mean_b)
        if slow_mean > 0:
            speedup_pct = (slow_mean - fast_mean) / slow_mean * 100.0
        else:
            speedup_pct = 0.0
        median_a = summary_a["median_ms"]
        median_b = summary_b["median_ms"]
        median_diff = median_a - median_b
        fast_median = min(median_a, median_b)
        slow_median = max(median_a, median_b)
        if slow_median > 0:
            median_speedup_pct = (
                (slow_median - fast_median) / slow_median * 100.0
            )
        else:
            median_speedup_pct = 0.0
        pairs[pair_key] = {
            "model_a": name_a,
            "model_b": name_b,
            "mean_diff_ms": mean_diff,
            "median_diff_ms": median_diff,
            "t": test["t"],
            "df": test["df"],
            "p_value": test["p_value"],
            "significant": test["significant"],
            "p_value_mann_whitney": mw_test["p_value"],
            "significant_mann_whitney": mw_test["significant"],
            "cliffs_delta": mw_test.get("cliffs_delta"),
            "cohens_d": cohens_d,
            "hedges_g": hedges_g,
            "speedup_pct": speedup_pct,
            "median_speedup_pct": median_speedup_pct,
            "faster": None,
            "status": "ok",
        }

    ok_pair_keys = [
        pair_key
        for pair_key, pair in pairs.items()
        if pair.get("status") == "ok"
    ]
    adjusted = _holm_bonferroni(
        [pairs[pair_key]["p_value"] for pair_key in ok_pair_keys]
    )
    adjusted_mw = _holm_bonferroni(
        [
            pairs[pair_key]["p_value_mann_whitney"]
            for pair_key in ok_pair_keys
        ]
    )
    for pair_key, p_value_adj, p_value_mw_adj in zip(
        ok_pair_keys, adjusted, adjusted_mw
    ):
        pair = pairs[pair_key]
        pair["p_value_adj"] = p_value_adj
        significant_adj = bool(p_value_adj < alpha)
        pair["significant_adj"] = significant_adj
        pair["p_value_mann_whitney_adj"] = p_value_mw_adj
        significant_mw_adj = bool(p_value_mw_adj < alpha)
        pair["significant_mann_whitney_adj"] = significant_mw_adj
        if primary_test == "mann_whitney":
            primary_significant = significant_mw_adj
            primary_diff = pair["median_diff_ms"]
        else:
            primary_significant = significant_adj
            primary_diff = pair["mean_diff_ms"]
        if primary_significant:
            if primary_diff == 0:
                if primary_test == "mann_whitney":
                    cliff = pair.get("cliffs_delta")
                    if cliff is not None and cliff < 0:
                        pair["faster"] = pair["model_a"]
                    elif cliff is not None and cliff > 0:
                        pair["faster"] = pair["model_b"]
                    else:
                        pair["faster"] = None
                else:
                    pair["faster"] = None
            else:
                pair["faster"] = (
                    pair["model_a"] if primary_diff < 0 else pair["model_b"]
                )

    result: Dict[str, Any] = {
        "models": summaries,
        "pairs": pairs,
        "confidence": 0.95,
        "alpha": alpha,
        "primary_test": primary_test,
    }

    if fancy_print:
        printable: Dict[str, Any] = {}
        for name, summary in summaries.items():
            if summary["status"] == "ok":
                printable[name] = (
                    f"mean={round(summary['mean_ms'], precision)}±"
                    f"{round(summary['std_ms'], precision)} ms "
                    f"CI95=[{round(summary['ci95_low_ms'], precision)}, "
                    f"{round(summary['ci95_high_ms'], precision)}]"
                )
            else:
                printable[name] = summary["status"]
        for pair_key, pair in pairs.items():
            if pair.get("status") == "ok":
                printable[pair_key] = (
                    f"p={pair['p_value']:.4g} "
                    f"p_adj={pair['p_value_adj']:.4g} "
                    f"d={pair['cohens_d']:.3g} "
                    f"speedup={pair['speedup_pct']:.2f}% "
                    f"faster={pair['faster']}"
                )
            else:
                printable[pair_key] = f"skipped ({pair.get('status')})"
        fancy_printer(printable, title="latency comparison (ms)")

    return result
