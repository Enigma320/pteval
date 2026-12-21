from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from ..utils import (
    fancy_printer,
    input_handler,
    mean_confidence_interval,
    model_handler,
    welch_t_test,
)
from .config import auto_update_defaults, tools_cfg
from .timing import get_inference_time


def _holm_bonferroni(p_values: List[float]) -> List[float]:
    """Adjust p-values with the Holm-Bonferroni step-down method."""
    count = len(p_values)
    if count == 0:
        return []
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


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
    **kwargs: Any,
) -> Dict[str, Any]:
    r"""Compare latency of two or more models with confidence intervals and tests.

    This function measures raw post-warmup latency runs for every model on the
    same device. It reports the mean, sample standard deviation, and 95%
    confidence interval for each model. For each pair it runs a two-sided
    Welch t-test, reports the raw p-value, the Holm-Bonferroni adjusted
    p-value across all testable pairs, and whether the difference is
    significant at level ``alpha`` after adjustment. Each pair also reports
    effect sizes (Cohen's d and Hedges' g) and the relative speedup in
    percent. Outlier filtering is disabled so the tests use all post-warmup
    runs. Model mode and device are restored.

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
        fancy_print (bool, optional): If ``True``, print a summary table.
            Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, Any]: Keys ``models``, ``pairs``, ``confidence``, and
        ``alpha``. ``models`` maps each model name to ``mean_ms``, ``std_ms``,
        ``ci95_low_ms``, ``ci95_high_ms``, ``runs``, and ``status``. ``pairs``
        maps ``"A vs B"`` to ``model_a``, ``model_b``, ``mean_diff_ms``
        (A minus B), ``t``, ``df``, ``p_value``, ``p_value_adj`` (Holm-
        Bonferroni), ``significant`` (unadjusted), ``significant_adj``
        (adjusted), ``cohens_d``, ``hedges_g``, ``speedup_pct`` (positive
        latency reduction of the faster model over the slower model in
        percent), ``faster`` (faster model name when ``significant_adj`` is
        ``True``, else ``None``), and ``status``. Pairs with an unavailable
        model have ``status`` set to the error tag.

    Raises:
        ValueError: If ``alpha`` is not between 0 and 1, if fewer than two
            models are given, or if timing arguments are invalid.

    Example:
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
        **call_kwargs,
    )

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
            summaries[name] = {
                "mean_ms": mean_ms,
                "std_ms": var ** 0.5,
                "ci95_low_ms": ci_low,
                "ci95_high_ms": ci_high,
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
        pairs[pair_key] = {
            "model_a": name_a,
            "model_b": name_b,
            "mean_diff_ms": mean_diff,
            "t": test["t"],
            "df": test["df"],
            "p_value": test["p_value"],
            "significant": test["significant"],
            "cohens_d": cohens_d,
            "hedges_g": hedges_g,
            "speedup_pct": speedup_pct,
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
    for pair_key, p_value_adj in zip(ok_pair_keys, adjusted):
        pair = pairs[pair_key]
        pair["p_value_adj"] = p_value_adj
        significant_adj = bool(p_value_adj < alpha)
        pair["significant_adj"] = significant_adj
        if significant_adj:
            pair["faster"] = (
                pair["model_a"]
                if pair["mean_diff_ms"] < 0
                else pair["model_b"]
            )

    result: Dict[str, Any] = {
        "models": summaries,
        "pairs": pairs,
        "confidence": 0.95,
        "alpha": alpha,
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
