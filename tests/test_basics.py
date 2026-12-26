from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import ExecutionTimer, evaluate_models, model_wrapper, tools, tools_cfg
from pteval.utils import adjust_dict_vals, find_tensor_device, input_handler


class _DummyCudaEvent:
    """Minimal stand-in for torch.cuda.Event on CPU-only environments."""

    def __init__(self, enable_timing: bool = False) -> None:
        self.enable_timing = enable_timing

    def record(self) -> None:
        pass

    def elapsed_time(self, other: _DummyCudaEvent) -> float:
        return 1.5


def test_get_count_par_preserves_eval_mode_and_trainable_filter():
    model = nn.Sequential(nn.Linear(4, 2))
    model.eval()

    assert tools.get_count_par(model, fancy_print=False)["model_1"] == 10
    assert not model.training

    # Verify trainable_only=True excludes frozen parameters (and evaluate_models respects it)
    model[0].bias.requires_grad_(False)
    assert tools.get_count_par(model, trainable_only=True, fancy_print=False)["model_1"] == 8
    assert tools.get_count_par(model, trainable_only=False, fancy_print=False)["model_1"] == 10

    eval_out = evaluate_models(
        model, inputs=None, metrics=["num_par"], devices="cpu", smart_units_format=False
    )
    assert eval_out["num_par"]["model_1"] == 8


def test_get_inference_time_preserves_numeric_return_with_fancy_print():
    model = nn.Sequential(nn.Linear(4, 2))
    x = torch.randn(1, 4)

    res_stats = tools.get_inference_time(
        model, x, device="cpu", fancy_print=True, frequency=6, skip_first=1, skip_last=1
    )
    assert isinstance(res_stats["model_1"], tuple)
    assert len(res_stats["model_1"]) == 2
    assert all(isinstance(v, float) for v in res_stats["model_1"])

    res_raw = tools.get_inference_time(
        model,
        x,
        device="cpu",
        fancy_print=True,
        frequency=6,
        skip_first=1,
        skip_last=1,
        return_raw_nums=True,
    )
    assert isinstance(res_raw["model_1"], list)
    assert len(res_raw["model_1"]) > 0
    assert all(isinstance(v, float) for v in res_raw["model_1"])


def test_get_inference_time_input_validation():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)

    with pytest.raises(ValueError, match="must be >= 0"):
        tools.get_inference_time(model, x, device="cpu", frequency=5, skip_first=-1, skip_last=0)

    with pytest.raises(ValueError, match="must be >= 0"):
        tools.get_inference_time(model, x, device="cpu", frequency=5, skip_first=0, skip_last=-1)

    with pytest.raises(ValueError, match="must be greater than"):
        tools.get_inference_time(model, x, device="cpu", frequency=4, skip_first=2, skip_last=2)

    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            tools.get_inference_time(model, x, device="cuda:0", frequency=4, skip_first=1, skip_last=1)


def test_get_inference_time_mocked_cuda_oom():
    class OOMModel(nn.Module):
        def to(self, *args, **kwargs):
            return self

        def forward(self, x):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    x = torch.randn(1, 4)
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.empty_cache"
    ), patch("torch.cuda.synchronize"), patch(
        "torch.cuda.Event", _DummyCudaEvent
    ), patch("pteval.tools.timing.push_to_device", side_effect=lambda data, dev: data):
        with pytest.warns(RuntimeWarning, match="CUDA OOM"):
            res = tools.get_inference_time(
                OOMModel(),
                x,
                device="cuda:0",
                fancy_print=True,
                frequency=4,
                skip_first=1,
                skip_last=1,
                ignore_oom=True,
            )
        assert res["model_1"] == "OutOfMem"

        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            tools.get_inference_time(
                OOMModel(),
                x,
                device="cuda:0",
                fancy_print=False,
                frequency=4,
                skip_first=1,
                skip_last=1,
                ignore_oom=False,
            )


def test_get_inference_time_handles_non_cuda_oom():
    class OOMModel(nn.Module):
        def __init__(self, fail_on_to: bool = False) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 2)
            self.fail_on_to = fail_on_to
            self.to_calls = 0

        def to(self, *args, **kwargs):
            self.to_calls += 1
            if self.fail_on_to and self.to_calls == 1:
                raise RuntimeError("MPS backend out of memory")
            return super().to(*args, **kwargs)

        def forward(self, x):
            if not self.fail_on_to:
                raise RuntimeError("MPS backend out of memory")
            return self.lin(x)

    x = torch.randn(2, 4)
    with pytest.warns(RuntimeWarning, match="OOM"):
        fixed = tools.get_inference_time(
            OOMModel(),
            x,
            device="cpu",
            frequency=4,
            skip_first=1,
            skip_last=1,
            ignore_oom=True,
            fancy_print=False,
        )
    assert fixed["model_1"] == "OutOfMem"

    meta = {}
    with pytest.warns(RuntimeWarning, match="OOM"):
        adaptive = tools.get_inference_time(
            OOMModel(),
            x,
            device="cpu",
            adaptive=True,
            ignore_oom=True,
            fancy_print=False,
            adaptive_meta_out=meta,
        )
    assert adaptive["model_1"] == "OutOfMem"
    assert meta["model_1"]["stopped_reason"] == "OutOfMem"

    with pytest.warns(RuntimeWarning, match="OOM"):
        prepared = tools.get_inference_time(
            OOMModel(fail_on_to=True),
            x,
            device="cpu",
            ignore_oom=True,
            fancy_print=False,
        )
    assert prepared["model_1"] == "OutOfMem"

    with pytest.warns(RuntimeWarning, match="OOM"):
        sweep = tools.sweep_batch_sizes(
            OOMModel(),
            x,
            batch_sizes=[1, 2, 4],
            device="cpu",
            frequency=4,
            skip_first=1,
            skip_last=1,
            ignore_oom=True,
            fancy_print=False,
        )
    assert [point["status"] for point in sweep["model_1"]] == ["OutOfMem"]


def test_evaluate_models_input_free_and_empty_sequential():
    model = nn.Sequential(nn.Linear(4, 2))
    prev_unpack = tools_cfg.auto_unpacking
    prev_handle = tools_cfg.handle_args

    out = evaluate_models(
        model, inputs=None, metrics=["num_par", "size"], devices="cpu", inputs_auto_unpacking=False
    )
    assert "num_par" in out and "size" in out
    assert tools_cfg.auto_unpacking is prev_unpack
    assert tools_cfg.handle_args is prev_handle

    # Empty nn.Sequential should be accepted as a valid 0-parameter model
    empty_out = evaluate_models(
        nn.Sequential(), inputs=None, metrics=["num_par", "size"], devices="cpu"
    )
    assert empty_out["num_par"]["model_1"] == 0
    assert empty_out["size"]["model_1"] == 0


def test_evaluate_models_restores_tools_cfg_on_error():
    model = nn.Linear(4, 2)
    prev_handle = tools_cfg.handle_args
    prev_unpack = tools_cfg.auto_unpacking

    # Error before metric loop (missing required inputs)
    with pytest.raises(ValueError, match="Inputs must be provided"):
        evaluate_models(
            model,
            inputs=None,
            metrics=["inf_cpu"],
            devices="cpu",
            inputs_auto_unpacking=not prev_unpack,
        )
    assert tools_cfg.handle_args is prev_handle
    assert tools_cfg.auto_unpacking is prev_unpack

    # Error inside metric loop (ensures try...finally restores global tools_cfg)
    with patch("pteval.integrated_evaluation.get_count_par", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            evaluate_models(
                model,
                inputs=None,
                metrics=["num_par"],
                devices="cpu",
                inputs_auto_unpacking=not prev_unpack,
            )
    assert tools_cfg.handle_args is prev_handle
    assert tools_cfg.auto_unpacking is prev_unpack


def test_input_handler_warns_on_missing_keys():
    x = torch.randn(1, 4)
    models_dict = {"a": nn.Linear(4, 2), "b": nn.Linear(4, 2)}

    with pytest.warns(UserWarning, match="No input provided"):
        input_handler(models_dict, {"a": x}, auto_unpacking=False)
    assert list(models_dict.keys()) == ["a"]


def test_adjust_dict_vals_mixed_tuples_and_status_strings():
    adjusted = adjust_dict_vals({"ok": (10.0, 2.0), "oom": "OutOfMem"}, num=1, _precision=2)
    assert adjusted == {"ok": "10.0±2.0", "oom": "OutOfMem"}


def test_find_tensor_device_edge_cases():
    x = torch.randn(1, 4)
    assert find_tensor_device(["no_tensor", 42]) is None
    assert find_tensor_device(["meta", x]) == x.device


def test_model_wrapper_parameters_device_and_generate():
    class DummyGenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 2)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.linear(input_ids)

        def generate(self, input_ids: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
            return self.linear(input_ids) * scale

    base = DummyGenModel()
    wrapped = model_wrapper(
        base,
        unpack_inputs=True,
        call_generate_attr=True,
        model_args={"scale": 2.0},
    )
    assert sum(p.numel() for p in wrapped.parameters()) == 10
    assert wrapped.device == torch.device("cpu")

    x = torch.randn(1, 4)
    with torch.no_grad():
        expected = base.generate(input_ids=x, scale=2.0)
        actual = wrapped({"input_ids": x})
    assert torch.allclose(actual, expected)

    # Parameter-less model should not crash when accessing .device
    empty_wrapped = model_wrapper(nn.Sequential(), unpack_inputs=False)
    assert empty_wrapped.device is None


def test_execution_timer_with_nn_module():
    model = nn.Sequential(nn.Linear(4, 2))
    x = torch.randn(1, 4)

    elapsed, out_y = ExecutionTimer.measure_function(model, x, print_result=False)
    assert elapsed >= 0.0
    assert out_y.shape == (1, 2)


def test_empty_model_parameter_details():
    details = tools.get_count_par_details(nn.Sequential(), fancy_print=False, auto_unit=False)
    assert details["model_1"]["Total"] == "0"
