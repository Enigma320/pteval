from __future__ import annotations

import copy
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from pteval import tools
from pteval.tools.runtimes import (
    ONNXRuntimeWrapper,
    _AutocastWrapper,
    _KeywordAdapter,
    build_runtime_variants,
    compare_runtimes,
    get_output_drift,
)

_HAS_TORCHSCRIPT = hasattr(torch.jit, "script") and hasattr(torch.jit, "trace")


def _tiny_model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))


def test_wrappers_accept_positional_and_keyword_inputs():
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    keyword_model = _KeywordAdapter(model)
    assert torch.allclose(keyword_model(x), model(x))
    assert torch.allclose(keyword_model(x=x), model(x))
    with pytest.raises(TypeError, match="requires an input"):
        keyword_model()
    with pytest.raises(TypeError, match="not both"):
        keyword_model(x, extra=x)

    amp_model = _AutocastWrapper(model, "cpu", torch.bfloat16)
    assert amp_model(x).shape == model(x).shape
    assert amp_model(x=x).shape == model(x).shape
    assert amp_model.training is True
    amp_model.eval()
    assert amp_model.model.training is False
    with pytest.raises(TypeError, match="not both"):
        amp_model(x, extra=x)


class TwoInput(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 2)

    def forward(self, x1, x2):
        return self.lin(x1 + x2)


class MappingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 2)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            return self.lin(input_ids)
        return self.lin(input_ids + attention_mask)


def test_get_output_drift_reports_errors_and_handles_output_containers():
    reference = nn.Linear(4, 2)
    same = nn.Linear(4, 2)
    same.load_state_dict(reference.state_dict())
    shifted = nn.Linear(4, 2)
    with torch.no_grad():
        shifted.weight.copy_(reference.weight)
        shifted.bias.copy_(reference.bias + 1.0)
    x = torch.randn(3, 4)
    drift = get_output_drift(
        reference, {"same": same, "shifted": shifted}, x, device="cpu"
    )
    assert drift["same"]["max_abs_err"] == pytest.approx(0.0, abs=1e-6)
    assert drift["same"]["mean_abs_err"] == pytest.approx(0.0, abs=1e-6)
    assert drift["same"]["cosine_sim"] == pytest.approx(1.0, abs=1e-6)
    assert drift["same"]["top1_match"] == 1.0
    assert drift["shifted"]["max_abs_err"] == pytest.approx(1.0, abs=1e-6)
    assert drift["shifted"]["mean_abs_err"] == pytest.approx(1.0, abs=1e-6)
    assert drift["shifted"]["cosine_sim"] < 1.0
    assert 0.0 <= drift["shifted"]["top1_match"] <= 1.0

    class DictOutput(nn.Module):
        def __init__(self, inner: nn.Module, offset: float = 0.0) -> None:
            super().__init__()
            self.inner = inner
            self.offset = offset

        def forward(self, x):
            return SimpleNamespace(logits=self.inner(x) + self.offset)

    class TupleOutput(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return (self.inner(x),)

    class MappingOutput(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return {"logits": self.inner(x)}

    shared_inner = nn.Linear(4, 2)
    ref = DictOutput(shared_inner)
    cand = DictOutput(copy.deepcopy(shared_inner), offset=0.5)
    out = get_output_drift(ref, {"cand": cand}, x)
    assert out["cand"]["max_abs_err"] == pytest.approx(0.5, abs=1e-5)
    assert out["cand"]["top1_match"] == 1.0
    out_tuple = get_output_drift(
        TupleOutput(nn.Linear(4, 2)), [TupleOutput(nn.Linear(4, 2))], x
    )
    assert "model_1" in out_tuple
    out_mapping = get_output_drift(
        MappingOutput(nn.Linear(4, 2)),
        {"model_1": MappingOutput(nn.Linear(4, 2))},
        x,
    )
    assert out_mapping["model_1"]["cosine_sim"] <= 1.0

    scalar_ref = nn.Linear(4, 1)
    drift_scalar = get_output_drift(scalar_ref, {"copy": nn.Linear(4, 1)}, x)
    assert "top1_match" not in drift_scalar["copy"]
    assert "rel_l2_err" in drift_scalar["copy"]
    assert drift_scalar["copy"]["nonfinite_count"] == 0

    class BadOutput(nn.Module):
        def forward(self, x):
            return 123

    with pytest.raises(TypeError, match="Cannot extract a tensor"):
        get_output_drift(BadOutput(), {"bad": BadOutput()}, x)


def test_get_output_drift_rejects_shape_mismatch_and_bad_candidates():
    class BadOutput(nn.Module):
        def forward(self, x):
            return x

    class DifferentShape(nn.Module):
        def forward(self, x):
            return x[:, :2]

    x = torch.randn(2, 4)
    with pytest.raises(ValueError, match="shape mismatch"):
        get_output_drift(BadOutput(), {"short": DifferentShape()}, x)

    with pytest.raises(ValueError, match="No valid candidate"):
        get_output_drift(BadOutput(), {}, x)


def test_onnxruntime_wrapper_forward_drift_and_size(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _tiny_model()
    x = torch.randn(3, 8)
    variants = build_runtime_variants(
        model, x, runtimes=("eager", "onnx"), onnx_dir=tmp_path
    )
    wrapper = variants["onnx"]
    assert isinstance(wrapper, ONNXRuntimeWrapper)
    assert wrapper.to("cpu") is wrapper
    onnx_path = tmp_path / "model.onnx"
    assert onnx_path.is_file()
    sizes = tools.get_size({"onnx": wrapper, "eager": variants["eager"]}, fancy_print=False)
    assert sizes["onnx"] == onnx_path.stat().st_size
    assert sizes["onnx"] > 0
    assert sizes["eager"] > 0

    with torch.no_grad():
        eager_out = variants["eager"](x)
        onnx_out = wrapper(x)
    assert torch.allclose(eager_out, onnx_out, atol=1e-5)
    assert torch.allclose(wrapper(x=x), onnx_out, atol=1e-5)
    with pytest.raises(TypeError, match="requires an input"):
        wrapper()
    with pytest.raises(TypeError, match="not both"):
        wrapper(x, extra=x)
    with pytest.raises(ValueError, match="expects 1 input"):
        wrapper((x, x))

    drift = get_output_drift(
        variants["eager"], {"onnx": wrapper}, x, device="cpu"
    )
    assert drift["onnx"]["max_abs_err"] < 1e-4
    assert drift["onnx"]["cosine_sim"] == pytest.approx(1.0, abs=1e-5)
    assert drift["onnx"]["top1_match"] == 1.0


def test_onnxruntime_wrapper_supports_tuple_and_mapping_inputs(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    two = TwoInput()
    x1 = torch.randn(3, 4)
    x2 = torch.randn(3, 4)
    variants = build_runtime_variants(
        two, (x1, x2), runtimes=("eager", "onnx"), onnx_dir=tmp_path
    )
    with torch.no_grad():
        expected = two(x1, x2)
        actual = variants["onnx"]((x1, x2))
    assert torch.allclose(expected, actual, atol=1e-5)

    mapping_dir = tmp_path / "mapping"
    mapping_model = MappingModel()
    mapping_input = {"input_ids": x1, "attention_mask": x2}
    mapping_variants = build_runtime_variants(
        mapping_model,
        mapping_input,
        runtimes=("eager", "onnx"),
        onnx_dir=mapping_dir,
    )
    with torch.no_grad():
        expected_map = mapping_model(**mapping_input)
        actual_map = mapping_variants["onnx"](mapping_input)
        actual_kw = mapping_variants["onnx"](**mapping_input)
    assert torch.allclose(expected_map, actual_map, atol=1e-5)
    assert torch.allclose(expected_map, actual_kw, atol=1e-5)


def test_onnxruntime_wrapper_errors_and_missing_dependencies(tmp_path):
    pytest.importorskip("onnxruntime")
    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        ONNXRuntimeWrapper(str(tmp_path / "missing.onnx"), device="cpu")

    from pteval.tools.runtimes import _export_onnx

    with patch("pteval.tools.runtimes.find_spec", return_value=None):
        with pytest.raises(ImportError, match="onnxruntime"):
            ONNXRuntimeWrapper(str(tmp_path / "x.onnx"))
        with pytest.raises(ImportError, match="'onnx' package"):
            _export_onnx(
                nn.Linear(2, 2), torch.randn(1, 2), str(tmp_path / "m.onnx")
            )

    onnx_file = tmp_path / "dummy.onnx"
    onnx_file.write_bytes(b"not a real model")
    with patch("pteval.tools.runtimes._require_onnxruntime") as req:
        req.return_value.get_available_providers.return_value = [
            "CPUExecutionProvider"
        ]
        with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
            ONNXRuntimeWrapper(str(onnx_file), device="cuda")


def test_build_runtime_variants_copies_model_and_validates_names():
    model = _tiny_model()
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    variants = build_runtime_variants(
        model, torch.randn(2, 8), runtimes=("eager", "amp", "int8")
    )
    assert set(variants) == {"eager", "amp", "int8"}
    assert variants["eager"] is not model
    assert variants["amp"].training is False
    assert model.training is True
    for key, value in model.state_dict().items():
        assert torch.equal(value, original_state[key])

    with pytest.raises(ValueError, match="at least one"):
        build_runtime_variants(model, runtimes=())
    with pytest.raises(ValueError, match="Unknown runtime"):
        build_runtime_variants(model, runtimes=("eager", "nope"))
    with pytest.raises(ValueError, match="duplicates"):
        build_runtime_variants(model, runtimes=("eager", "eager"))
    with pytest.raises(ValueError, match="inputs are required"):
        build_runtime_variants(model, runtimes=("eager", "onnx"))

    with patch("torch.compile", None):
        with pytest.raises(RuntimeError, match="torch.compile"):
            build_runtime_variants(
                model, torch.randn(2, 8), runtimes=("eager", "compile")
            )

    with patch(
        "pteval.tools.runtimes._validate_device",
        return_value=torch.device("cuda:0"),
    ):
        with pytest.raises(ValueError, match="CPU only"):
            build_runtime_variants(
                model, torch.randn(2, 8), runtimes=("eager", "int8"), device="cuda:0"
            )


def test_build_runtime_variants_fp16_error_on_cpu_and_bf16_ok():
    model = nn.Linear(4, 2)
    x = torch.randn(1, 4)
    bf16 = build_runtime_variants(model, x, runtimes=("eager", "bf16"))
    assert torch.allclose(bf16["eager"](x), model(x))
    assert bf16["bf16"](x).shape == (1, 2)
    with pytest.raises(ValueError, match="CPU autocast supports torch.bfloat16 only"):
        build_runtime_variants(model, x, runtimes=("eager", "fp16"))


def test_int8_and_onnx_int8_variants_and_drift(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _tiny_model()
    x = torch.randn(2, 8)
    variants = build_runtime_variants(
        model,
        x,
        runtimes=("eager", "int8", "onnx", "onnx_int8"),
        onnx_dir=tmp_path,
    )
    assert set(variants) == {"eager", "int8", "onnx", "onnx_int8"}
    assert (tmp_path / "model_int8.onnx").is_file()
    assert tools.get_size(variants, fancy_print=False)["onnx_int8"] > 0
    drift = get_output_drift(variants["eager"], variants, x)
    assert set(drift) == set(variants)
    assert drift["int8"]["cosine_sim"] > 0.9
    assert drift["onnx_int8"]["cosine_sim"] > 0.9
    assert drift["eager"]["max_abs_err"] == 0.0


def test_int8_and_onnx_int8_requested_together_use_distinct_engines(tmp_path):
    from pteval.tools import runtimes as module

    class _FakeORTWrapper(nn.Module):
        created = []

        def __init__(self, onnx_path, device="cpu"):
            super().__init__()
            self.onnx_path = onnx_path
            self.device = device
            self._shared_owner = None
            _FakeORTWrapper.created.append(self)

    conv_model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1),
    )
    x = torch.randn(1, 3, 8, 8)
    torch_dynamic_calls = []

    def fake_quantize_torch(model):
        torch_dynamic_calls.append(model)
        return nn.Linear(4, 2)

    def fake_export(model, inputs, path, opset=None):
        del model, inputs, opset
        with open(path, "w"):
            pass

    def fake_onnx_quant(src, dst):
        del src
        with open(dst, "w"):
            pass

    with patch.object(
        module, "ONNXRuntimeWrapper", _FakeORTWrapper
    ), patch.object(
        module, "_is_conv_heavy", return_value=True
    ), patch.object(
        module, "find_spec", return_value=object()
    ), patch.object(
        module, "_export_onnx", side_effect=fake_export
    ), patch.object(
        module, "_quantize_onnx_model", side_effect=fake_onnx_quant
    ), patch.object(
        module, "_quantize_torch_dynamic", side_effect=fake_quantize_torch
    ):
        both = build_runtime_variants(
            conv_model,
            x,
            runtimes=("eager", "int8", "onnx_int8"),
            onnx_dir=tmp_path / "both",
        )
        assert not isinstance(both["int8"], _FakeORTWrapper)
        assert isinstance(both["onnx_int8"], _FakeORTWrapper)
        assert len(torch_dynamic_calls) == 1

        alone = build_runtime_variants(
            conv_model,
            x,
            runtimes=("eager", "int8"),
            onnx_dir=tmp_path / "alone",
        )
        assert isinstance(alone["int8"], _FakeORTWrapper)
        assert len(torch_dynamic_calls) == 1


def _fake_compiled_factory():
    class FakeCompiled(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, *args, **kwargs):
            if not hasattr(self, "_cold_done"):
                self._cold_done = True
                time.sleep(0.02)
            return self.inner(*args, **kwargs)

    def compile_fn(mod, mode="default", backend="inductor"):
        assert isinstance(mod, nn.Module)
        assert mode == "default"
        assert backend == "inductor"
        return FakeCompiled(mod)

    return compile_fn


def test_compare_runtimes_reports_speedup_overhead_drift_and_exports(tmp_path):
    model = _tiny_model()
    x = torch.randn(4, 8)
    with patch("torch.compile", side_effect=_fake_compiled_factory()):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile", "amp"),
            device="cpu",
            frequency=8,
            skip_first=2,
            skip_last=1,
            fancy_print=False,
        )
    assert out["speedup"]["eager"] == 1.0
    assert out["speedup"]["amp"] > 0
    assert out["compile_overhead_ms"]["eager"] is None
    assert out["compile_overhead_ms"]["amp"] is None
    assert out["compile_overhead_ms"]["compile"] is not None
    assert out["compile_overhead_ms"]["compile"] > 0.0
    assert out["breakeven_runs"]["eager"] is None
    assert "breakeven_runs" in out
    assert out["breakeven_runs"]["compile"] is None or (
        isinstance(out["breakeven_runs"]["compile"], int)
        and out["breakeven_runs"]["compile"] >= 0
    )
    assert out["max_abs_err"]["eager"] == 0.0
    assert out["cosine_sim"]["eager"] == pytest.approx(1.0, abs=1e-6)
    assert out["cosine_sim"]["compile"] <= 1.0
    assert out["inf_cpu"]["eager"] > 0
    assert "inf_cpu_p50" in out
    assert "throughput_cpu" in out
    assert "size" in out
    assert set(out["speedup"]) == {"eager", "compile", "amp"}

    json_path = tmp_path / "runtimes.json"
    with patch("torch.compile", side_effect=_fake_compiled_factory()):
        exported = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            device="cpu",
            frequency=6,
            skip_first=2,
            skip_last=1,
            export_format="json",
            export_path=str(json_path),
            fancy_print=False,
        )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["_environment"]["device"] == "cpu"
    assert payload["_environment"]["timed_runs"] == 6
    assert "compile" in payload and "eager" in payload
    assert "speedup (x)" in payload["compile"]
    assert exported["compile_overhead_ms"]["compile"] > 0

    csv_path = tmp_path / "runtimes.csv"
    compare_runtimes(
        model,
        x,
        runtimes=("eager",),
        frequency=5,
        skip_first=1,
        skip_last=1,
        export_format="csv",
        export_path=str(csv_path),
        fancy_print=False,
    )
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "Model" in csv_text
    assert "speedup" in csv_text

    latex_path = tmp_path / "runtimes.tex"
    compare_runtimes(
        model,
        x,
        runtimes=("eager",),
        frequency=5,
        skip_first=1,
        skip_last=1,
        export_format="latex",
        export_path=str(latex_path),
        include_latex_comments=True,
        fancy_print=False,
    )
    latex_text = latex_path.read_text(encoding="utf-8")
    assert "% pteval-environment pteval_version:" in latex_text
    assert r"\begin{tabular}" in latex_text


def test_compare_runtimes_default_runtimes_and_validation_with_onnx(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _tiny_model()
    x = torch.randn(2, 8)
    with patch("torch.compile", side_effect=_fake_compiled_factory()):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile", "amp", "onnx"),
            frequency=6,
            skip_first=2,
            skip_last=1,
            fancy_print=False,
        )
    assert set(out["speedup"]) == {"eager", "compile", "amp", "onnx"}
    assert out["max_abs_err"]["onnx"] < 1e-4
    assert out["cosine_sim"]["onnx"] == pytest.approx(1.0, abs=1e-4)
    assert out["size"]["onnx"] > 0

    with pytest.raises(ValueError, match="must include 'eager'"):
        compare_runtimes(
            model, x, runtimes=("amp",), frequency=5, skip_first=1, skip_last=1
        )
    with pytest.raises(TypeError, match="inputs must not be None"):
        compare_runtimes(model, None, runtimes=("eager",), fancy_print=False)


def test_compare_runtimes_with_mapping_and_tuple_inputs(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    x1 = torch.randn(2, 4)
    x2 = torch.randn(2, 4)
    mapping = {"input_ids": x1, "attention_mask": x2}
    out = compare_runtimes(
        MappingModel(),
        mapping,
        runtimes=("eager", "onnx"),
        frequency=5,
        skip_first=1,
        skip_last=1,
        fancy_print=False,
    )
    assert out["max_abs_err"]["onnx"] < 1e-4

    two = TwoInput()
    out_two = compare_runtimes(
        two,
        (x1, x2),
        runtimes=("eager", "onnx"),
        frequency=5,
        skip_first=1,
        skip_last=1,
        fancy_print=False,
    )
    assert out_two["cosine_sim"]["onnx"] == pytest.approx(1.0, abs=1e-4)


def test_compare_runtimes_onnx_default_tmpdir_and_fancy_print(capsys):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    out = compare_runtimes(
        model,
        x,
        runtimes=("eager", "onnx"),
        frequency=5,
        skip_first=1,
        skip_last=1,
        fancy_print=True,
        export_format="markdown",
    )
    captured = capsys.readouterr()
    assert "runtime comparison" in captured.out
    assert "| Model" in captured.out
    assert out["speedup"]["onnx"] > 0
    assert out["compile_overhead_ms"]["eager"] is None
    assert out["compile_overhead_ms"]["onnx"] > 0.0
    assert out["breakeven_runs"]["eager"] is None


def test_onnxruntime_wrapper_exports_manages_tempdir_and_context_manager(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _tiny_model()
    x = torch.randn(2, 8)
    wrapper = ONNXRuntimeWrapper(copy.deepcopy(model).eval(), x, device="cpu")
    tmpdir = wrapper._tmpdir
    assert tmpdir is not None and os.path.isdir(tmpdir)
    assert wrapper.to("cpu") is wrapper
    with torch.no_grad():
        assert torch.allclose(wrapper(x), model(x), atol=1e-5)
    wrapper.close()
    assert not os.path.exists(tmpdir)
    with pytest.raises(ValueError, match="Provide an onnx_path"):
        ONNXRuntimeWrapper()
    with pytest.raises(ValueError, match="inputs are required"):
        ONNXRuntimeWrapper(copy.deepcopy(model))

    explicit = tmp_path / "explicit.onnx"
    with ONNXRuntimeWrapper(
        copy.deepcopy(model).eval(), x, onnx_path=str(explicit)
    ) as ctx:
        assert isinstance(ctx, ONNXRuntimeWrapper)
        assert ctx._tmpdir is None
        assert explicit.is_file()
    assert explicit.is_file()


def test_int8_conv_heavy_uses_ort_or_falls_back_cleanly():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from pteval.tools.runtimes import _is_conv_heavy

    conv_model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1),
    )
    assert _is_conv_heavy(conv_model) is True
    assert _is_conv_heavy(_tiny_model()) is False
    x = torch.randn(1, 3, 8, 8)
    variants = build_runtime_variants(conv_model, x, runtimes=("eager", "int8"))
    int8_model = variants["int8"]
    with torch.no_grad():
        out = int8_model(x)
    assert out.shape == (1, 8, 8, 8)
    drift = get_output_drift(variants["eager"], {"int8": int8_model}, x)
    assert drift["int8"]["cosine_sim"] > 0.5
    if isinstance(int8_model, ONNXRuntimeWrapper):
        int8_model.close()


def test_compare_runtimes_include_environment_and_compile_options():
    model = _tiny_model()
    x = torch.randn(2, 8)

    def compile_fn(mod, mode="max-autotune", backend="eager"):
        assert mode == "max-autotune"
        assert backend == "eager"
        return mod

    with patch("torch.compile", side_effect=compile_fn):
        out = compare_runtimes(
            model,
            x,
            runtimes=("eager", "compile"),
            compile_mode="max-autotune",
            compile_backend="eager",
            include_environment=True,
            frequency=5,
            skip_first=1,
            skip_last=1,
            fancy_print=False,
        )
    assert out["environment"]["device"] == "cpu"
    assert out["environment"]["timed_runs"] == 5
    assert "breakeven_runs" in out


def test_build_runtime_variants_reports_removed_torchscript_api():
    with patch.object(torch.jit, "script", None, create=True), patch.object(
        torch.jit, "trace", None, create=True
    ):
        with pytest.raises(RuntimeError, match="TorchScript is not available"):
            build_runtime_variants(
                _tiny_model(), torch.randn(2, 8), runtimes=("torchscript",)
            )


def test_build_runtime_variants_torchscript_shared_timing_loop():
    if not _HAS_TORCHSCRIPT:
        pytest.skip("PyTorch 2.16 removed torch.jit.script and torch.jit.trace")
    model = _tiny_model()
    x = torch.randn(2, 8)
    variants = build_runtime_variants(model, x, runtimes=("eager", "torchscript"))
    assert set(variants) == {"eager", "torchscript"}
    with torch.no_grad():
        assert torch.allclose(
            variants["eager"](x), variants["torchscript"](x), atol=1e-5
        )
    with pytest.raises(ValueError, match="inputs are required to build TorchScript"):
        build_runtime_variants(model, runtimes=("eager", "torchscript"))
    out = compare_runtimes(
        model,
        x,
        runtimes=("eager", "torchscript"),
        frequency=5,
        skip_first=1,
        skip_last=1,
        compute_significance=True,
        fancy_print=False,
    )
    assert set(out["speedup"]) == {"eager", "torchscript"}
    assert out["n_total"]["torchscript"] == 3
    assert out["n_retained"]["torchscript"] == 3
    assert 0.0 <= out["p_value_mann_whitney"]["torchscript"] <= 1.0


def test_public_exports():
    import pteval

    for name in (
        "ONNXRuntimeWrapper",
        "build_runtime_variants",
        "compare_runtimes",
        "get_output_drift",
    ):
        assert hasattr(pteval, name)
        assert hasattr(tools, name)
        assert name in pteval.__all__
