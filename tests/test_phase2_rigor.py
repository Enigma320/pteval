from __future__ import annotations

import random as random_module
from collections import UserDict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import evaluate_models, tools
from pteval.utils import bootstrap_ci, mann_whitney_u_test, model_handler
from pteval.utils import stats as stats_module


def test_model_handler_does_not_mutate_caller_dict():
    caller_dict = {"good": nn.Linear(4, 2), "bad": "not_a_module"}
    with pytest.warns(UserWarning, match="not a valid torch.nn.Module"):
        cleaned = model_handler(caller_dict)
    assert list(cleaned.keys()) == ["good"]
    assert "bad" in caller_dict  # original dict untouched


def test_input_handler_accepts_single_hf_mapping_and_batch_encoding():
    class DummyTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 2)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.proj(input_ids * attention_mask)

    class FakeBatchEncoding(UserDict):
        pass

    hf_input = FakeBatchEncoding(
        {"input_ids": torch.randn(1, 4), "attention_mask": torch.ones(1, 4)}
    )
    out = evaluate_models(
        DummyTransformer(),
        inputs=hf_input,
        metrics=["num_par", "inf_cpu"],
        devices="cpu",
        frequency_inference=4,
        skip_first_inference=1,
        skip_last_inference=1,
    )
    assert "inf_cpu" in out and "model_1" in out["inf_cpu"]


def test_get_inference_time_restores_training_mode():
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    model.train()
    x = torch.randn(2, 4)

    tools.get_inference_time(
        model, x, device="cpu", fancy_print=False, frequency=4, skip_first=1, skip_last=1
    )
    assert model.training is True


def test_get_gpu_mem_usage_reraises_non_oom_and_respects_ignore_oom_false():
    class BadShapeModel(nn.Module):
        def to(self, *args, **kwargs):
            return self

        def cpu(self):
            return self

        def forward(self, x):
            raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")

    class OOMModel(nn.Module):
        def to(self, *args, **kwargs):
            return self

        def cpu(self):
            return self

        def forward(self, x):
            raise RuntimeError("CUDA out of memory")

    x = torch.randn(1, 4)
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.synchronize"
    ), patch("torch.cuda.empty_cache"), patch(
        "torch.cuda.memory_allocated", return_value=0
    ), patch("pteval.tools.memory.push_to_device", side_effect=lambda d, dev: d):
        with pytest.raises(RuntimeError, match="cannot be multiplied"):
            tools.get_gpu_mem_usage(BadShapeModel(), x, fancy_print=False, ignore_oom=True)

        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            tools.get_gpu_mem_usage(OOMModel(), x, fancy_print=False, ignore_oom=False)


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2 == 1:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _record_bootstrap(monkeypatch, values, seed=11):
    draws = []
    real_random = random_module.Random

    class RecordingRandom:
        def __init__(self, seed_value):
            self._rng = real_random(seed_value)

        def choices(self, population, k):
            result = self._rng.choices(population, k=k)
            draws.append(list(result))
            return result

    calls = []
    real_inv = stats_module._normal_inv_cdf

    def recording_inv(probability):
        calls.append(probability)
        return real_inv(probability)

    monkeypatch.setattr(stats_module.random, "Random", RecordingRandom)
    monkeypatch.setattr(stats_module, "_normal_inv_cdf", recording_inv)
    result = bootstrap_ci(
        values,
        stat="median",
        method="bca",
        n_resamples=200,
        seed=seed,
    )
    return result, draws, calls


def test_bootstrap_ci_bca_tied_medians_halve_equal_ranks(monkeypatch):
    values = [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
    result, draws, calls = _record_bootstrap(monkeypatch, values)
    distribution = sorted(_median(draw) for draw in draws)
    estimate = result["estimate"]
    less = sum(1 for value in distribution if value < estimate)
    equal = sum(1 for value in distribution if value == estimate)
    expected = (less + 0.5 * equal) / len(distribution)
    expected = min(
        max(expected, 1.0 / (2.0 * len(distribution))),
        1.0 - 1.0 / (2.0 * len(distribution)),
    )
    assert calls[0] == pytest.approx(expected)
    assert len(calls) == 3
    assert result["low"] <= estimate <= result["high"]
    assert result["low"] <= result["high"]


def test_bootstrap_ci_bca_denominator_guard_falls_back_to_percentile(monkeypatch):
    # Right-skewed data gives positive acceleration, which makes the BCa
    # denominator non-positive for large z.
    values = [1.0, 1.0, 1.0, 99.0, 100.0]
    monkeypatch.setattr(stats_module, "_normal_inv_cdf", lambda probability: 1e6)
    guarded = bootstrap_ci(
        values, stat="median", method="bca", n_resamples=300, seed=5
    )
    baseline = bootstrap_ci(
        values, stat="median", method="percentile", n_resamples=300, seed=5
    )
    assert guarded["low"] == pytest.approx(baseline["low"])
    assert guarded["high"] == pytest.approx(baseline["high"])
    assert guarded["low"] <= guarded["estimate"] <= guarded["high"]


def test_bootstrap_ci_bca_shifts_right_skewed_interval_upward():
    values = [1.0, 1.0, 1.0, 99.0, 100.0]
    bca = bootstrap_ci(
        values, stat="mean", method="bca", n_resamples=400, seed=5
    )
    percentile = bootstrap_ci(
        values, stat="mean", method="percentile", n_resamples=400, seed=5
    )
    bca_midpoint = (bca["low"] + bca["high"]) / 2.0
    percentile_midpoint = (percentile["low"] + percentile["high"]) / 2.0
    assert bca_midpoint > percentile_midpoint


def _compare_with_runs(monkeypatch, runs, primary_test, **patches):
    def fake_timing(*args, **kwargs):
        return {name: list(values) for name, values in runs.items()}

    monkeypatch.setattr("pteval.tools.statistics.get_inference_time", fake_timing)
    for target, replacement in patches.items():
        monkeypatch.setattr(f"pteval.tools.statistics.{target}", replacement)
    models = {"model_1": nn.Linear(4, 2), "model_2": nn.Linear(4, 2)}
    return tools.compare_models(
        models,
        torch.randn(2, 4),
        device="cpu",
        primary_test=primary_test,
        frequency=8,
        skip_first=2,
        skip_last=1,
        fancy_print=False,
    )


def _significant_mw(sample_a, sample_b, alpha=0.05):
    result = mann_whitney_u_test(sample_a, sample_b, alpha=alpha)
    result["p_value"] = 1e-4
    result["significant"] = True
    return result


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        (
            {
                "model_1": [1.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                "model_2": [2.0, 2.0, 2.0, 2.0, 3.0, 3.0],
            },
            "model_1",
        ),
        (
            {
                "model_1": [2.0, 2.0, 2.0, 2.0, 3.0, 3.0],
                "model_2": [1.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            },
            "model_2",
        ),
    ],
)
def test_compare_models_mann_whitney_zero_median_uses_cliffs_delta(
    monkeypatch, runs, expected
):
    out = _compare_with_runs(
        monkeypatch,
        runs,
        "mann_whitney",
        mann_whitney_u_test=_significant_mw,
    )
    pair = out["pairs"]["model_1 vs model_2"]
    assert pair["median_diff_ms"] == 0.0
    assert pair["cliffs_delta"] != 0.0
    assert pair["faster"] == expected


def test_compare_models_welch_zero_mean_difference_returns_none(monkeypatch):
    def significant_welch(sample_a, sample_b, alpha=0.05):
        return {
            "t": 0.0,
            "df": float(len(sample_a) + len(sample_b) - 2),
            "p_value": 1e-4,
            "alpha": alpha,
            "significant": True,
        }

    runs = {
        "model_1": [1.0, 2.0, 3.0, 4.0],
        "model_2": [1.0, 2.0, 3.0, 4.0],
    }
    out = _compare_with_runs(
        monkeypatch, runs, "welch", welch_t_test=significant_welch
    )
    pair = out["pairs"]["model_1 vs model_2"]
    assert pair["mean_diff_ms"] == 0.0
    assert pair["significant_adj"] is True
    assert pair["faster"] is None


def test_get_macs_thop_cleans_buffers_and_restores_training_mode():
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    model.train()
    x = torch.randn(2, 4)
    size_before = tools.get_size(model, fancy_print=False)["model_1"]

    def fake_profile(mod, inputs, verbose=False):
        assert not mod.training
        assert not torch.is_grad_enabled()
        for m in mod.modules():
            m.register_buffer("total_ops", torch.zeros(1))
            m.register_buffer("total_params", torch.zeros(1))
        return 1234.0, 56.0

    fake_thop = SimpleNamespace(profile=fake_profile)
    with patch("pteval.tools.complexity.calflops_exist", return_value=False), patch(
        "pteval.tools.complexity.thop_exist", return_value=True
    ), patch.dict("sys.modules", {"thop": fake_thop}):
        res = tools.get_macs(model, x, fancy_print=False)

    assert res["model_1"] == 1234
    assert model.training is True
    assert tools.get_size(model, fancy_print=False)["model_1"] == size_before
    assert all("total_ops" not in m._buffers for m in model.modules())
