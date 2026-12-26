from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import sys
import time
import types
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval.tools.runtimes import (
    ONNXRuntimeWrapper,
    compare_runtimes,
    get_output_drift,
)
from pteval.tools.scaling import get_max_batch_size
from pteval.utils import holm_bonferroni


class _FakeSession:
    instances = []

    def __init__(self, path, providers=None, provider_options=None):
        self.path = path
        self.providers = list(providers or [])
        self.provider_options = provider_options
        self.run_inputs = []
        _FakeSession.instances.append(self)

    def get_inputs(self):
        return [types.SimpleNamespace(name="input_0")]

    def get_outputs(self):
        return [
            types.SimpleNamespace(
                name="output_0", shape=["batch", "features"], type="tensor(float)"
            )
        ]

    def run(self, output_names, ort_inputs):
        self.run_inputs.append(ort_inputs)
        return [ort_inputs["input_0"] * 2.0]


@contextlib.contextmanager
def _fake_onnxruntime(providers=("CPUExecutionProvider",), session_cls=_FakeSession):
    ort_module = types.ModuleType("onnxruntime")
    ort_module.get_available_providers = lambda: list(providers)
    ort_module.InferenceSession = session_cls
    onnx_module = types.ModuleType("onnx")
    if hasattr(session_cls, "instances"):
        session_cls.instances = []

    def fake_find_spec(name):
        return object() if name in {"onnx", "onnxruntime"} else None

    with patch.dict(sys.modules, {"onnxruntime": ort_module, "onnx": onnx_module}):
        with patch("pteval.tools.runtimes.find_spec", side_effect=fake_find_spec):
            yield ort_module


def test_onnxruntime_wrapper_size_forward_and_missing_dependency(tmp_path):
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"x" * 321)
    with _fake_onnxruntime():
        wrapper = ONNXRuntimeWrapper(str(onnx_file), device="cpu")
        assert wrapper._pteval_size_bytes == 321
        x = torch.ones(2, 3)
        out = wrapper(x)
        assert torch.allclose(out, torch.full((2, 3), 2.0))
        assert wrapper.to("cpu") is wrapper
        wrapper.eval()
        with torch.no_grad():
            assert torch.allclose(wrapper(x=x), out)

    with _fake_onnxruntime(("CPUExecutionProvider",)):
        with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
            ONNXRuntimeWrapper(str(onnx_file), device="cuda:0")

    with patch("pteval.tools.runtimes.find_spec", return_value=None):
        with pytest.raises(ImportError, match="onnxruntime"):
            ONNXRuntimeWrapper(str(onnx_file))


def test_forward_io_binding_binds_static_cuda_output_without_cpu_copy(tmp_path):
    class _RecordingIOBinding:
        def __init__(self):
            self.inputs = []
            self.output = None
            self.copied = False
            self.synchronized_inputs = 0
            self.synchronized_outputs = 0

        def bind_input(self, **kwargs):
            self.inputs.append(kwargs)

        def bind_output(self, **kwargs):
            self.output = kwargs

        def synchronize_inputs(self):
            self.synchronized_inputs += 1

        def synchronize_outputs(self):
            self.synchronized_outputs += 1

        def copy_outputs_to_cpu(self):
            self.copied = True
            raise AssertionError("copy_outputs_to_cpu must not be called")

    class _StaticSession:
        last = None

        def __init__(self, path, providers=None, provider_options=None):
            self.binding = _RecordingIOBinding()
            self.ran = False
            self.provider_options = provider_options
            _StaticSession.last = self

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_0")]

        def get_outputs(self):
            return [
                types.SimpleNamespace(
                    name="output_0", shape=[2, 3], type="tensor(float)"
                )
            ]

        def io_binding(self):
            return self.binding

        def run_with_iobinding(self, binding):
            self.ran = True

    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    with _fake_onnxruntime(
        ("CPUExecutionProvider", "CUDAExecutionProvider"),
        session_cls=_StaticSession,
    ):
        wrapper = ONNXRuntimeWrapper(str(onnx_file), device="cuda:0")
        wrapper._device = torch.device("cpu")
        x = torch.ones(2, 3)
        out = wrapper._forward_io_binding({"input_0": x})
    session = _StaticSession.last
    binding = session.binding
    assert session.ran is True
    assert binding.copied is False
    assert binding.synchronized_inputs == 1
    assert binding.synchronized_outputs == 1
    assert binding.inputs[0]["device_type"] == "cuda"
    assert binding.inputs[0]["buffer_ptr"] == x.data_ptr()
    assert binding.output["device_type"] == "cuda"
    assert binding.output["buffer_ptr"] == out.data_ptr()
    assert out.shape == (2, 3)
    assert out.dtype == torch.float32


def test_onnxruntime_wrapper_export_owns_and_cleans_tempdir(tmp_path):
    def fake_export(model, inputs, path, opset=None):
        with open(path, "wb") as handle:
            handle.write(b"onnx")

    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    with _fake_onnxruntime(), patch(
        "pteval.tools.runtimes._export_onnx", side_effect=fake_export
    ):
        wrapper = ONNXRuntimeWrapper(model, x)
        tempdir = wrapper._tmpdir
        assert tempdir is not None and os.path.isdir(tempdir)
        assert wrapper._pteval_size_bytes == 4
        wrapper.close()
        assert not os.path.exists(tempdir)

        explicit = tmp_path / "explicit.onnx"
        with ONNXRuntimeWrapper(model, x, onnx_path=str(explicit)) as ctx:
            assert ctx._tmpdir is None
            assert explicit.is_file()


def test_get_output_drift_identical_perturbed_and_containers():
    torch.manual_seed(0)
    ref = nn.Linear(4, 3)
    x = torch.randn(5, 4)

    zero = get_output_drift(ref, {"copy": copy.deepcopy(ref)}, x)
    assert zero["copy"]["max_abs_err"] == pytest.approx(0.0, abs=1e-6)
    assert zero["copy"]["mean_abs_err"] == pytest.approx(0.0, abs=1e-6)
    assert zero["copy"]["cosine_sim"] == pytest.approx(1.0, abs=1e-6)
    assert zero["copy"]["top1_match"] == 1.0

    class OffsetModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner(x) + 0.5

    perturbed = get_output_drift(ref, {"shifted": OffsetModel(copy.deepcopy(ref))}, x)
    assert perturbed["shifted"]["max_abs_err"] == pytest.approx(0.5, abs=1e-5)
    assert perturbed["shifted"]["mean_abs_err"] == pytest.approx(0.5, abs=1e-5)
    assert perturbed["shifted"]["cosine_sim"] < 1.0

    class TupleModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return (self.inner(x),)

    tuple_drift = get_output_drift(
        TupleModel(ref), {"copy": TupleModel(copy.deepcopy(ref))}, x
    )
    assert tuple_drift["copy"]["max_abs_err"] == pytest.approx(0.0, abs=1e-6)

    class DictModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return {"logits": self.inner(x)}

    dict_drift = get_output_drift(
        DictModel(ref), {"copy": DictModel(copy.deepcopy(ref))}, x
    )
    assert dict_drift["copy"]["cosine_sim"] == pytest.approx(1.0, abs=1e-6)

    class LogitsModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return types.SimpleNamespace(logits=self.inner(x))

    obj_drift = get_output_drift(
        LogitsModel(ref), {"copy": LogitsModel(copy.deepcopy(ref))}, x
    )
    assert obj_drift["copy"]["top1_match"] == 1.0


class _RestoreErrorModel(nn.Module):
    def __init__(self, message):
        super().__init__()
        self.lin = nn.Linear(4, 2)
        self.message = message
        self.to_calls = 0

    def forward(self, x):
        return self.lin(x)

    def to(self, *args, **kwargs):
        self.to_calls += 1
        if self.to_calls >= 2:
            raise RuntimeError(self.message)
        return super().to(*args, **kwargs)


def test_get_output_drift_restore_oom_warns_and_non_oom_reraises():
    x = torch.randn(2, 4)
    ref = _RestoreErrorModel("CUDA out of memory. Tried to allocate 1 GiB")
    with pytest.warns(RuntimeWarning, match="CUDA OOM"):
        drift = get_output_drift(ref, {"copy": nn.Linear(4, 2)}, x)
    assert "copy" in drift
    assert ref.to_calls == 2

    bad = _RestoreErrorModel("restore failed for another reason")
    with pytest.raises(RuntimeError, match="restore failed"):
        get_output_drift(bad, {"copy": nn.Linear(4, 2)}, x)


def test_get_max_batch_size_restore_oom_warns_and_non_oom_reraises():
    x = torch.randn(2, 4)
    model = _RestoreErrorModel("CUDA out of memory. Tried to allocate 1 GiB")
    with pytest.warns(RuntimeWarning, match="CUDA OOM"):
        out = get_max_batch_size(
            model,
            x,
            device="cpu",
            min_batch_size=1,
            max_batch_size=4,
            fancy_print=False,
        )
    assert out == {"model_1": 4}
    assert model.to_calls == 2

    bad = _RestoreErrorModel("restore failed for another reason")
    with pytest.raises(RuntimeError, match="restore failed"):
        get_max_batch_size(
            bad,
            x,
            device="cpu",
            min_batch_size=1,
            max_batch_size=4,
            fancy_print=False,
        )


class _SlowFirstCompiled(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            time.sleep(0.03)
        return self.inner(*args, **kwargs)


def _fake_compile_factory():
    def compile_fn(mod, mode="default", backend="inductor"):
        return _SlowFirstCompiled(mod)

    return compile_fn


def _fake_raw_results():
    return {
        "inf_cpu": {
            "eager": {
                "mean": 10.0, "std": 0.1, "p50": 10.0, "p95": 11.0, "p99": 12.0
            },
            "compile": {
                "mean": 4.0, "std": 0.1, "p50": 4.0, "p95": 4.5, "p99": 5.0
            },
        },
        "inf_cpu_p50": {"eager": 10.0, "compile": 4.0},
        "size": {"eager": 256, "compile": 256},
    }


def test_compare_runtimes_overhead_breakeven_and_offload_forwarding():
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    with patch("torch.compile", side_effect=_fake_compile_factory()), patch(
        "pteval.integrated_evaluation.evaluate_models",
        return_value=_fake_raw_results(),
    ) as eval_mock:
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            device="cpu",
            frequency=5,
            skip_first=1,
            skip_last=1,
            fancy_print=False,
        )

    kwargs = eval_mock.call_args.kwargs
    assert kwargs["offload_per_iter"] is False
    assert kwargs["include_percentiles"] is True
    overhead = out["compile_overhead_ms"]["compile"]
    assert overhead > 0.0
    assert out["breakeven_runs"]["eager"] is None
    assert out["breakeven_runs"]["compile"] == math.ceil(overhead / (10.0 - 4.0))
    assert out["speedup"]["eager"] == pytest.approx(1.0)
    assert out["speedup"]["compile"] == pytest.approx(2.5)
    assert out["max_abs_err"]["eager"] == pytest.approx(0.0, abs=1e-6)
    assert out["cosine_sim"]["compile"] == pytest.approx(1.0, abs=1e-6)


def test_compare_runtimes_cold_run_for_ort_backed_int8():
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)

    class _FakeORTWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.02)
            return model(*args, **kwargs)

        def close(self):
            pass

    raw = {
        "inf_cpu": {
            "eager": {"mean": 10.0, "std": 0.1, "p50": 10.0},
            "int8": {"mean": 8.0, "std": 0.1, "p50": 8.0},
        },
        "size": {"eager": 256, "int8": 128},
    }

    fake_ort = _FakeORTWrapper()

    def fake_build(*args, **kwargs):
        setup_out = kwargs.get("setup_times_out")
        if setup_out is not None:
            setup_out.update({"eager": 1.0, "int8": 20.0})
        return {"eager": model, "int8": fake_ort}

    with patch(
        "pteval.tools.runtimes.build_runtime_variants", side_effect=fake_build
    ), patch(
        "pteval.tools.runtimes.ONNXRuntimeWrapper", _FakeORTWrapper
    ), patch(
        "pteval.integrated_evaluation.evaluate_models", return_value=raw
    ), patch(
        "pteval.tools.runtimes.get_output_drift", return_value={}
    ):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "int8"),
            frequency=5,
            skip_first=1,
            skip_last=1,
            fancy_print=False,
        )
    assert fake_ort.calls == 1
    assert out["compile_overhead_ms"]["int8"] > 25.0

    def fake_pytorch_build(*args, **kwargs):
        setup_out = kwargs.get("setup_times_out")
        if setup_out is not None:
            setup_out.update({"eager": 1.0, "int8": 20.0})
        return {"eager": model, "int8": nn.Linear(4, 2)}

    with patch(
        "pteval.tools.runtimes.build_runtime_variants",
        side_effect=fake_pytorch_build,
    ), patch(
        "pteval.integrated_evaluation.evaluate_models", return_value=raw
    ), patch(
        "pteval.tools.runtimes.get_output_drift", return_value={}
    ):
        pytorch_out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "int8"),
            frequency=5,
            skip_first=1,
            skip_last=1,
            fancy_print=False,
        )
    assert pytorch_out["compile_overhead_ms"]["int8"] == pytest.approx(20.0)


def test_compare_runtimes_warns_when_per_runtime_drift_fails():
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    raw = {
        "inf_cpu": {
            "eager": {"mean": 10.0, "std": 0.1, "p50": 10.0},
            "compile": {"mean": 4.0, "std": 0.1, "p50": 4.0},
        },
        "size": {"eager": 256, "compile": 256},
    }

    def fake_build(*args, **kwargs):
        return {"eager": model, "compile": copy.deepcopy(model)}

    with patch(
        "pteval.tools.runtimes.build_runtime_variants", side_effect=fake_build
    ), patch(
        "pteval.integrated_evaluation.evaluate_models", return_value=raw
    ), patch(
        "pteval.tools.runtimes.get_output_drift",
        side_effect=RuntimeError("drift boom"),
    ):
        with pytest.warns(
            RuntimeWarning,
            match="Output drift failed for runtime 'compile'",
        ):
            out = compare_runtimes(
                model,
                x,
                runtimes=("eager", "compile"),
                frequency=5,
                skip_first=1,
                skip_last=1,
                fancy_print=False,
            )
    assert "max_abs_err" not in out


def test_compare_runtimes_forwards_bootstrap_seed():
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    raw = {
        "inf_cpu": {
            "eager": {"mean": 10.0, "std": 0.1, "p50": 10.0},
            "compile": {"mean": 4.0, "std": 0.1, "p50": 4.0},
        },
        "size": {"eager": 256, "compile": 256},
    }

    def fake_build(*args, **kwargs):
        return {"eager": model, "compile": copy.deepcopy(model)}

    with patch(
        "pteval.tools.runtimes.build_runtime_variants", side_effect=fake_build
    ), patch(
        "pteval.integrated_evaluation.evaluate_models", return_value=raw
    ) as eval_mock:
        compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            frequency=5,
            skip_first=1,
            skip_last=1,
            adaptive=True,
            bootstrap_seed=123,
            fancy_print=False,
        )
    assert eval_mock.call_args.kwargs["bootstrap_seed"] == 123


def test_compare_runtimes_setup_overhead_for_torchscript_and_onnx():
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)

    def fake_build(*args, **kwargs):
        setup_out = kwargs.get("setup_times_out")
        if setup_out is not None:
            setup_out.update(
                {"eager": 1.0, "torchscript": 20.0, "onnx": 50.0}
            )
        return {"eager": model, "torchscript": model, "onnx": model}

    raw = {
        "inf_cpu": {
            "eager": {"mean": 10.0, "std": 0.1, "p50": 10.0},
            "torchscript": {"mean": 8.0, "std": 0.1, "p50": 8.0},
            "onnx": {"mean": 4.0, "std": 0.1, "p50": 4.0},
        },
        "size": {"eager": 256, "torchscript": 256, "onnx": 256},
    }

    with patch(
        "pteval.tools.runtimes.build_runtime_variants", side_effect=fake_build
    ), patch(
        "pteval.integrated_evaluation.evaluate_models", return_value=raw
    ):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "torchscript", "onnx"),
            device="cpu",
            frequency=5,
            skip_first=1,
            skip_last=1,
            fancy_print=False,
        )

    assert out["compile_overhead_ms"]["eager"] is None
    assert out["compile_overhead_ms"]["torchscript"] == pytest.approx(20.0)
    onnx_overhead = out["compile_overhead_ms"]["onnx"]
    assert onnx_overhead is not None and onnx_overhead > 0.0
    assert out["breakeven_runs"]["torchscript"] == 10
    assert out["breakeven_runs"]["onnx"] == math.ceil(onnx_overhead / (10.0 - 4.0))


def test_compare_runtimes_cold_run_oom_keeps_overhead_none():
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)

    class _ColdOOM(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    def compile_fn(mod, mode="default", backend="inductor"):
        return _ColdOOM(mod)

    with patch("torch.compile", side_effect=compile_fn), patch(
        "pteval.integrated_evaluation.evaluate_models",
        return_value=_fake_raw_results(),
    ):
        with pytest.warns(RuntimeWarning, match="setup overhead"):
            out = compare_runtimes(
                model,
                x,
                runtimes=("eager", "compile"),
                device="cpu",
                frequency=5,
                skip_first=1,
                skip_last=1,
                ignore_oom=True,
                fancy_print=False,
            )
    assert out["compile_overhead_ms"]["compile"] is None
    assert out["breakeven_runs"]["compile"] is None


def test_compare_runtimes_significance_holm_bonferroni_adjustment():
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    raw_runs = {
        "eager": [10.0, 10.1, 9.9, 10.0, 10.05],
        "compile": [4.0, 4.1, 3.9, 4.0, 4.05],
        "amp": [10.0, 10.02, 9.98, 10.01, 9.99],
    }
    raw = {
        "inf_cpu": {
            "eager": {"mean": 10.0, "std": 0.1, "p50": 10.0},
            "compile": {"mean": 4.0, "std": 0.1, "p50": 4.0},
            "amp": {"mean": 10.0, "std": 0.1, "p50": 10.0},
        },
        "size": {"eager": 256, "compile": 256, "amp": 256},
    }

    def fake_evaluate(*args, **kwargs):
        runs_out = kwargs.get("latency_runs_out")
        if runs_out is not None:
            runs_out.update(raw_runs)
        return raw

    with patch("torch.compile", side_effect=_fake_compile_factory()), patch(
        "pteval.integrated_evaluation.evaluate_models",
        side_effect=fake_evaluate,
    ):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile", "amp"),
            frequency=5,
            skip_first=1,
            skip_last=1,
            compute_significance=True,
            fancy_print=False,
        )
    compared = ["compile", "amp"]
    expected = holm_bonferroni([out["p_value"][name] for name in compared])
    expected_mw = holm_bonferroni(
        [out["p_value_mann_whitney"][name] for name in compared]
    )
    assert out["p_value_adj"]["eager"] == 1.0
    assert out["significant_adj"]["eager"] is False
    assert out["p_value_mann_whitney_adj"]["eager"] == 1.0
    assert out["significant_mann_whitney_adj"]["eager"] is False
    for name, p_adj, p_mw_adj in zip(compared, expected, expected_mw):
        assert out["p_value_adj"][name] == pytest.approx(p_adj)
        assert out["significant_adj"][name] is bool(p_adj < 0.05)
        assert out["p_value_mann_whitney_adj"][name] == pytest.approx(p_mw_adj)
        assert out["significant_mann_whitney_adj"][name] is bool(p_mw_adj < 0.05)
        assert out["p_value_adj"][name] >= out["p_value"][name]
        assert out["p_value_mann_whitney_adj"][name] >= out["p_value_mann_whitney"][name]
    assert out["p_value_adj"]["compile"] == pytest.approx(
        min(1.0, 2.0 * out["p_value"]["compile"])
    )


def test_compare_runtimes_significance_and_z_scores_forwarding():
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    raw_runs = {
        "eager": [10.0, 10.1, 9.9, 10.0, 10.05],
        "compile": [4.0, 4.1, 3.9, 4.0, 4.05],
    }

    def fake_evaluate(*args, **kwargs):
        runs_out = kwargs.get("latency_runs_out")
        if runs_out is not None:
            runs_out.update(raw_runs)
        return _fake_raw_results()

    with patch("torch.compile", side_effect=_fake_compile_factory()), patch(
        "pteval.integrated_evaluation.evaluate_models",
        side_effect=fake_evaluate,
    ) as eval_mock:
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            frequency=5,
            skip_first=1,
            skip_last=1,
            z_scores_t=4.0,
            compute_significance=True,
            fancy_print=False,
        )
    assert eval_mock.call_count == 1
    assert eval_mock.call_args.kwargs["z_scores_t"] == 4.0
    assert eval_mock.call_args.kwargs["latency_runs_out"] is not None
    assert eval_mock.call_args.kwargs["latency_counts_out"] is not None
    assert out["p_value"]["eager"] == 1.0
    assert out["significant"]["eager"] is False
    assert 0.0 <= out["p_value"]["compile"] < 0.05
    assert out["significant"]["compile"] is True
    assert out["p_value_mann_whitney"]["eager"] == 1.0
    assert out["significant_mann_whitney"]["eager"] is False
    assert 0.0 <= out["p_value_mann_whitney"]["compile"] < 0.05
    assert out["significant_mann_whitney"]["compile"] is True


@pytest.mark.parametrize(
    ("fmt", "suffix", "marker"),
    [
        ("json", ".json", "_environment"),
        ("csv", ".csv", "Model"),
        ("markdown", ".md", "| Model"),
        ("latex", ".tex", r"\begin{tabular}"),
    ],
)
def test_compare_runtimes_exports(tmp_path, fmt, suffix, marker):
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    raw = {
        "inf_cpu": {
            "eager": {
                "mean": 2.0, "std": 0.1, "p50": 2.0, "p95": 2.1, "p99": 2.2
            }
        },
        "size": {"eager": 64},
    }
    path = tmp_path / ("out" + suffix)
    with patch("pteval.integrated_evaluation.evaluate_models", return_value=raw):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager",),
            frequency=4,
            skip_first=1,
            skip_last=1,
            export_format=fmt,
            export_path=str(path),
            include_latex_comments=(fmt == "latex"),
            fancy_print=False,
        )
    text = path.read_text(encoding="utf-8")
    assert marker in text
    assert "speedup" in out
    if fmt == "json":
        payload = json.loads(text)
        assert payload["_environment"]["device"] == "cpu"
        assert "environment" not in payload["eager"]
        assert payload["eager"]["speedup (x)"] == pytest.approx(1.0)
        assert payload["eager"]["size (B)"] == 64
        assert payload["eager"]["inf_cpu (ms)"] == pytest.approx(2.0)
    if fmt == "csv":
        header = text.splitlines()[0]
        assert "environment" not in header
        assert "inf_cpu (ms)" in header
        assert "size (B)" in header
        assert "speedup (x)" in header
        assert "p_value (vs eager)" in header
        assert "significant (vs eager)" in header
    if fmt == "latex":
        assert "% pteval-environment pteval_version:" in text


def test_compare_runtimes_missing_onnx_dependency_raises_importerror():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)

    def fake_find_spec(name):
        return None if name == "onnx" else object()

    with patch("pteval.tools.runtimes.find_spec", side_effect=fake_find_spec):
        with pytest.raises(ImportError, match="'onnx' package"):
            compare_runtimes(
                model,
                x,
                runtimes=("eager", "onnx"),
                frequency=4,
                skip_first=1,
                skip_last=1,
                fancy_print=False,
            )


def test_get_output_drift_rejects_partial_per_model_inputs():
    ref = nn.Linear(4, 2)
    cand_a = copy.deepcopy(ref)
    cand_b = copy.deepcopy(ref)
    x = torch.randn(2, 4)

    with pytest.raises(ValueError, match="missing: b"):
        get_output_drift(ref, {"a": cand_a, "b": cand_b}, {"a": x}, device="cpu")

    drift = get_output_drift(
        ref, {"a": cand_a, "b": cand_b}, {"a": x, "b": x}, device="cpu"
    )
    assert set(drift) == {"a", "b"}
    assert drift["a"]["max_abs_err"] == pytest.approx(0.0, abs=1e-6)
    assert drift["b"]["max_abs_err"] == pytest.approx(0.0, abs=1e-6)
