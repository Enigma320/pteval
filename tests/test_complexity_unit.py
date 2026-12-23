from __future__ import annotations

import sys
import types
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import tools


class FakeCalFlopsPipline:
    """Minimal stand-in for calflops.calculate_pipline.CalFlopsPipline."""

    instances = []
    init_error = None
    start_error = None
    forward_error = None
    end_error = None
    flops_value = 1000.0
    macs_value = 500.0

    def __init__(self, model, include_backPropagation=False, compute_bp_factor=2):
        self.model = model
        self.include_backPropagation = include_backPropagation
        self.compute_bp_factor = compute_bp_factor
        self.events = []
        FakeCalFlopsPipline.instances.append(self)
        if FakeCalFlopsPipline.init_error is not None:
            raise FakeCalFlopsPipline.init_error

    def start_flops_calculate(self, ignore_list=None):
        self.events.append("start")
        if FakeCalFlopsPipline.start_error is not None:
            raise FakeCalFlopsPipline.start_error

    def get_total_flops(self, as_string=False):
        assert as_string is False
        return FakeCalFlopsPipline.flops_value

    def get_total_macs(self, as_string=False):
        assert as_string is False
        return FakeCalFlopsPipline.macs_value

    def end_flops_calculate(self):
        self.events.append("end")
        if FakeCalFlopsPipline.end_error is not None:
            raise FakeCalFlopsPipline.end_error


@pytest.fixture
def fake_calflops():
    FakeCalFlopsPipline.instances = []
    FakeCalFlopsPipline.init_error = None
    FakeCalFlopsPipline.start_error = None
    FakeCalFlopsPipline.forward_error = None
    FakeCalFlopsPipline.end_error = None
    FakeCalFlopsPipline.flops_value = 1000.0
    FakeCalFlopsPipline.macs_value = 500.0

    fake_pipeline = types.ModuleType("calflops.calculate_pipline")
    fake_pipeline.CalFlopsPipline = FakeCalFlopsPipline
    fake_pkg = types.ModuleType("calflops")
    fake_pkg.calculate_pipline = fake_pipeline

    with patch.dict(
        sys.modules,
        {
            "calflops": fake_pkg,
            "calflops.calculate_pipline": fake_pipeline,
        },
    ):
        yield FakeCalFlopsPipline


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self.seen_training = []
        self.seen_grad_enabled = []
        self.raise_forward = None

    def forward(self, x):
        self.seen_training.append(self.training)
        self.seen_grad_enabled.append(torch.is_grad_enabled())
        if self.raise_forward is not None:
            raise self.raise_forward
        return self.linear(x)


def test_get_flops_calflops_success_restores_training_and_cleans_up(fake_calflops):
    model = RecordingModel().train()
    x = torch.randn(2, 4)

    with patch("pteval.tools.complexity.calflops_exist", return_value=True):
        result = tools.get_flops(model, x, fancy_print=False)

    assert result == {"model_1": 1000}
    assert model.training is True
    assert model.seen_training == [False]
    assert model.seen_grad_enabled == [False]
    instance = fake_calflops.instances[0]
    assert instance.events == ["start", "end"]
    assert instance.include_backPropagation is False
    assert instance.compute_bp_factor == 2


def test_get_macs_calflops_success_restores_training_and_cleans_up(fake_calflops):
    model = RecordingModel().train()
    x = torch.randn(2, 4)

    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=True
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        result = tools.get_macs(model, x, fancy_print=False)

    assert result == {"model_1": 500}
    assert model.training is True
    assert model.seen_training == [False]
    assert model.seen_grad_enabled == [False]
    assert fake_calflops.instances[0].events == ["start", "end"]


@pytest.mark.parametrize("tool_name", ["get_flops", "get_macs"])
def test_calflops_start_failure_restores_training_and_calls_end(
    fake_calflops, tool_name
):
    fake_calflops.start_error = RuntimeError("start failed")
    model = RecordingModel().train()
    x = torch.randn(2, 4)
    tool = getattr(tools, tool_name)
    warning_match = "Cannot estimate FLOPs" if tool_name == "get_flops" else "Cannot estimate MACs"

    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=True
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        with pytest.warns(RuntimeWarning, match=warning_match):
            result = tool(model, x, fancy_print=False)

    assert result == {"model_1": "ERROR"}
    assert model.training is True
    assert fake_calflops.instances[0].events == ["start", "end"]


@pytest.mark.parametrize("tool_name", ["get_flops", "get_macs"])
def test_calflops_oom_during_forward_is_reported_as_error(fake_calflops, tool_name):
    model = RecordingModel().train()
    model.raise_forward = RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    x = torch.randn(2, 4)

    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=True
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        with pytest.warns(RuntimeWarning, match="CUDA out of memory"):
            result = getattr(tools, tool_name)(model, x, fancy_print=False)

    assert result == {"model_1": "ERROR"}
    assert model.training is True
    assert fake_calflops.instances[0].events == ["start", "end"]


@pytest.mark.parametrize("tool_name", ["get_flops", "get_macs"])
def test_calflops_init_failure_restores_training(fake_calflops, tool_name):
    fake_calflops.init_error = RuntimeError("init failed")
    model = RecordingModel().train()
    x = torch.randn(2, 4)
    warning_match = "Cannot estimate FLOPs" if tool_name == "get_flops" else "Cannot estimate MACs"

    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=True
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        with pytest.warns(RuntimeWarning, match=warning_match):
            result = getattr(tools, tool_name)(model, x, fancy_print=False)

    assert result == {"model_1": "ERROR"}
    assert model.training is True
    assert model.seen_training == []


@pytest.mark.parametrize("tool_name", ["get_flops", "get_macs"])
def test_calflops_end_failure_does_not_mask_forward_error(fake_calflops, tool_name):
    fake_calflops.end_error = RuntimeError("end failed")
    model = RecordingModel().train()
    model.raise_forward = RuntimeError("forward boom")
    x = torch.randn(2, 4)

    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=True
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        with pytest.warns(RuntimeWarning, match="forward boom") as records:
            result = getattr(tools, tool_name)(model, x, fancy_print=False)

    assert result == {"model_1": "ERROR"}
    assert model.training is True
    assert all("end failed" not in str(record.message) for record in records)
    assert fake_calflops.instances[0].events == ["start", "end"]


def test_get_flops_end_failure_after_success_warns_and_keeps_value(fake_calflops):
    fake_calflops.end_error = RuntimeError("end failed")
    model = RecordingModel().train()
    x = torch.randn(2, 4)

    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=True
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        with pytest.warns(RuntimeWarning, match="cleanup failed"):
            result = tools.get_flops(model, x, fancy_print=False)

    assert result == {"model_1": 1000}
    assert model.training is True
    assert fake_calflops.instances[0].events == ["start", "end"]


def test_get_macs_end_failure_after_success_warns_and_keeps_value(fake_calflops):
    fake_calflops.end_error = RuntimeError("end failed")
    model = RecordingModel().train()
    x = torch.randn(2, 4)

    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=True
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        with pytest.warns(RuntimeWarning, match="cleanup failed"):
            result = tools.get_macs(model, x, fancy_print=False)

    assert result == {"model_1": 500}
    assert model.training is True
    assert fake_calflops.instances[0].events == ["start", "end"]


def test_calflops_pipeline_import_fallback_and_clear_error():
    from pteval.tools import complexity

    saved = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "calflops" or name.startswith("calflops.")
    }
    try:
        pkg = types.ModuleType("calflops")
        pipeline = types.ModuleType("calflops.calculate_pipeline")
        pipeline.CalFlopsPipline = FakeCalFlopsPipline
        pkg.calculate_pipeline = pipeline
        sys.modules["calflops"] = pkg
        sys.modules["calflops.calculate_pipeline"] = pipeline
        assert complexity._load_calflops_pipeline() is FakeCalFlopsPipline

        for name in list(sys.modules):
            if name == "calflops" or name.startswith("calflops."):
                del sys.modules[name]
        sys.modules["calflops"] = types.ModuleType("calflops")
        with pytest.raises(ImportError, match="CalFlopsPipline"):
            complexity._load_calflops_pipeline()
    finally:
        for name in list(sys.modules):
            if name == "calflops" or name.startswith("calflops."):
                del sys.modules[name]
        sys.modules.update(saved)


def test_macs_import_error_when_neither_backend_exists():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with patch(
        "pteval.tools.complexity.calflops_exist", return_value=False
    ), patch("pteval.tools.complexity.thop_exist", return_value=False):
        with pytest.raises(ImportError, match="calflops.*thop"):
            tools.get_macs(model, x, fancy_print=False)


def test_flops_import_error_when_calflops_missing():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with patch("pteval.tools.complexity.calflops_exist", return_value=False):
        with pytest.raises(ImportError, match="calflops"):
            tools.get_flops(model, x, fancy_print=False, backend="calflops")


def test_count_par_details_depth_trainable_precision_and_validation():
    model = nn.Sequential(nn.Linear(10, 5), nn.Linear(5, 2))
    model[1].weight.requires_grad_(False)

    depth0 = tools.get_count_par_details(
        model, max_depth=0, auto_unit=False, fancy_print=False
    )["model_1"]
    assert depth0 == {"Total": "57"}

    depth1 = tools.get_count_par_details(
        model, max_depth=1, auto_unit=False, fancy_print=False
    )["model_1"]
    assert depth1["Total"] == "57"
    assert len(depth1) > 1

    depth4 = tools.get_count_par_details(
        model, max_depth=4, auto_unit=False, fancy_print=False
    )["model_1"]
    weight_key = next(key for key in depth4 if key.strip().endswith("0.weight"))
    assert depth4[weight_key].startswith("  ")
    assert "50" in depth4[weight_key]
    assert "(5, 10)" in depth4[weight_key]
    assert all(isinstance(value, str) for value in depth4.values())

    all_parameters = tools.get_count_par_details(
        model,
        max_depth=4,
        trainable_only=False,
        auto_unit=False,
        fancy_print=False,
    )["model_1"]
    assert all_parameters["Total"] == "67"

    big_model = nn.Linear(1000, 1000)
    rounded = tools.get_count_par_details(
        big_model, auto_unit=True, precision=1, fancy_print=False
    )["model_1"]["Total"]
    precise = tools.get_count_par_details(
        big_model, auto_unit=True, precision=3, fancy_print=False
    )["model_1"]["Total"]
    raw_string = tools.get_count_par_details(
        big_model, auto_unit=False, fancy_print=False
    )["model_1"]["Total"]
    assert rounded == "1.0M"
    assert precise == "1.001M"
    assert raw_string == "1001000"

    with pytest.raises(ValueError, match="max_depth must be >= 0"):
        tools.get_count_par_details(model, max_depth=-1, fancy_print=False)


def test_get_size_batchnorm_buffers_and_dtype_sizes():
    model = nn.BatchNorm2d(4)
    assert tools.get_size(model, fancy_print=False)["model_1"] == 72
    assert (
        tools.get_size(model, fancy_print=False, include_buffers=False)["model_1"]
        == 32
    )

    model.half()
    assert tools.get_size(model, fancy_print=False)["model_1"] == 40
    assert (
        tools.get_size(model, fancy_print=False, include_buffers=False)["model_1"]
        == 16
    )


def test_get_size_uses_pteval_size_bytes_override():
    model = nn.Linear(4, 2)
    model._pteval_size_bytes = 12345
    assert tools.get_size(model, fancy_print=False)["model_1"] == 12345
    assert (
        tools.get_size(model, fancy_print=False, include_buffers=False)["model_1"]
        == 12345
    )
    model._pteval_size_bytes = 0
    assert tools.get_size(model, fancy_print=False)["model_1"] == 0


def test_lazy_linear_is_skipped_before_init_and_counted_after_forward():
    model = nn.LazyLinear(4)
    assert tools.get_count_par(model, fancy_print=False)["model_1"] == 0
    assert tools.get_size(model, fancy_print=False)["model_1"] == 0
    assert (
        tools.get_count_par_details(model, auto_unit=False, fancy_print=False)[
            "model_1"
        ]["Total"]
        == "0"
    )

    _ = model(torch.randn(2, 3))
    assert isinstance(model.weight, nn.Parameter)
    assert tools.get_count_par(model, fancy_print=False)["model_1"] == 16
    assert tools.get_size(model, fancy_print=False)["model_1"] == 64
    assert (
        tools.get_count_par_details(model, auto_unit=False, fancy_print=False)[
            "model_1"
        ]["Total"]
        == "16"
    )
