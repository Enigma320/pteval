"""Runtime comparison across eager, compiled, scripted, and ONNX engines.

Builds and times runtime variants of one model, compares each variant with the
eager baseline, and reports speedup, build overhead, breakeven runs, output
drift, and significance. Wraps ONNX Runtime sessions as PyTorch modules so the
timing tools can measure them.

Key entry points: :func:`compare_runtimes`, :func:`build_runtime_variants`,
:func:`get_output_drift`, and :class:`ONNXRuntimeWrapper`.
"""

from __future__ import annotations

import copy
import inspect
import math
import os
import shutil
import tempfile
import time
import warnings
import weakref
from collections.abc import Mapping
from importlib.util import find_spec
from typing import Any, Dict, Iterable, List, Optional, Union

import torch
import torch.nn as nn

from ..utils import (
    classify_pt_error,
    export_table,
    fancy_printer,
    get_model_device,
    holm_bonferroni,
    input_handler,
    mann_whitney_u_test,
    model_handler,
    model_wrapper,
    push_to_device,
    welch_t_test,
)
from ..utils.device import _make_amp_ctx, _validate_device
from ..utils.formatting import normalize_export_format
from .config import auto_update_defaults, tools_cfg
from .environment import get_environment_info
from .timing import ExecutionTimer, _inference_mode_ctx

__all__ = [
    "ONNXRuntimeWrapper",
    "build_runtime_variants",
    "compare_runtimes",
    "get_output_drift",
]

_SUPPORTED_RUNTIMES = (
    "eager",
    "compile",
    "torchscript",
    "amp",
    "fp16",
    "bf16",
    "int8",
    "onnx",
    "onnx_int8",
)

_INSTALL_HINT = "Install it via: pip install pteval[runtimes]"


def _require_onnx() -> None:
    if find_spec("onnx") is None:
        raise ImportError(f"ONNX export needs the 'onnx' package. {_INSTALL_HINT}")


def _require_onnxruntime() -> Any:
    if find_spec("onnxruntime") is None:
        raise ImportError(
            f"ONNX Runtime needs the 'onnxruntime' package. {_INSTALL_HINT}"
        )
    import onnxruntime as ort

    return ort


def _require_torch_compile() -> Any:
    compile_fn = getattr(torch, "compile", None)
    if not callable(compile_fn):
        raise RuntimeError(
            "The 'compile' runtime needs torch.compile, which requires PyTorch >= 2.0."
        )
    return compile_fn


class _KeywordAdapter(nn.Module):
    """Accept either a positional input or keyword inputs and call the model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: Any = None, **kwargs: Any) -> Any:
        if x is None:
            if not kwargs:
                raise TypeError("forward() requires an input.")
            x = kwargs
        elif kwargs:
            raise TypeError(
                "forward() accepts one positional input or keyword inputs, not both."
            )
        return self.model(x)


class _AutocastWrapper(nn.Module):
    """Run a model inside ``torch.autocast`` for AMP, FP16, or BF16 timing."""

    def __init__(
        self,
        model: nn.Module,
        device_type: str,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.device_type = device_type
        self.amp_dtype = amp_dtype
        self._amp_ctx = _make_amp_ctx(device_type, True, amp_dtype)

    def forward(self, x: Any = None, **kwargs: Any) -> Any:
        if x is None:
            if not kwargs:
                raise TypeError("forward() requires an input.")
            x = kwargs
        elif kwargs:
            raise TypeError(
                "forward() accepts one positional input or keyword inputs, not both."
            )
        with self._amp_ctx():
            return self.model(x)


class _ONNXInputAdapter(nn.Module):
    """Replay the original input layout for a flat list of ONNX inputs."""

    def __init__(self, model: nn.Module, kind: str, keys: Any) -> None:
        super().__init__()
        self.model = model
        self.kind = kind
        self.keys = keys

    def forward(self, *args: torch.Tensor) -> Any:
        if self.kind == "tensor":
            return self.model(args[0])
        if self.kind == "mapping":
            return self.model({key: tensor for key, tensor in zip(self.keys, args)})
        if self.kind == "list":
            return self.model(list(args))
        return self.model(tuple(args))


def _iter_tensors(data: Any) -> Any:
    if isinstance(data, torch.Tensor):
        yield data
    elif isinstance(data, Mapping):
        for value in data.values():
            yield from _iter_tensors(value)
    elif isinstance(data, (list, tuple)):
        for item in data:
            yield from _iter_tensors(item)


def _flatten_inputs(x: Any, input_names: Any) -> Dict[str, torch.Tensor]:
    """Map an input structure to an ONNX Runtime input-name dictionary."""
    if isinstance(x, torch.Tensor):
        if len(input_names) != 1:
            raise ValueError(
                f"ONNX model expects {len(input_names)} inputs, got 1 tensor."
            )
        return {input_names[0]: x}
    if isinstance(x, Mapping) and all(
        name in x and isinstance(x[name], torch.Tensor) for name in input_names
    ):
        return {name: x[name] for name in input_names}
    if isinstance(x, (Mapping, list, tuple)):
        tensors = list(_iter_tensors(x))
        if len(tensors) != len(input_names):
            raise ValueError(
                f"ONNX model expects {len(input_names)} input tensors, "
                f"got {len(tensors)}."
            )
        return {name: tensor for name, tensor in zip(input_names, tensors)}
    raise TypeError(
        f"Unsupported input type for ONNX Runtime: {type(x).__name__}."
    )


def _torch_to_numpy_dtype(np: Any, dtype: torch.dtype) -> Any:
    mapping = {
        torch.float32: np.float32,
        torch.float64: np.float64,
        torch.float16: np.float16,
        torch.int64: np.int64,
        torch.int32: np.int32,
        torch.int16: np.int16,
        torch.int8: np.int8,
        torch.uint8: np.uint8,
        torch.bool: np.bool_,
    }
    if dtype == torch.bfloat16:
        raise TypeError(
            "ONNX Runtime CUDA io_binding cannot bind torch.bfloat16 buffers; "
            "use FP32 ONNX or an autocast runtime."
        )
    if dtype not in mapping:
        raise TypeError(
            f"Unsupported input dtype for ONNX Runtime io_binding: {dtype}."
        )
    return mapping[dtype]


def _onnx_type_to_torch_dtype(onnx_type: str) -> torch.dtype:
    mapping = {
        "tensor(float)": torch.float32,
        "tensor(float16)": torch.float16,
        "tensor(double)": torch.float64,
        "tensor(int64)": torch.int64,
        "tensor(int32)": torch.int32,
        "tensor(int16)": torch.int16,
        "tensor(int8)": torch.int8,
        "tensor(uint8)": torch.uint8,
        "tensor(bool)": torch.bool,
        "tensor(bfloat16)": torch.bfloat16,
    }
    if onnx_type not in mapping:
        raise TypeError(
            f"Unsupported output type for ONNX Runtime io_binding: {onnx_type}."
        )
    return mapping[onnx_type]


def _onnx_type_to_numpy_dtype(np: Any, onnx_type: str) -> Any:
    return _torch_to_numpy_dtype(np, _onnx_type_to_torch_dtype(onnx_type))


def _cleanup_dir(path: str) -> None:
    """Remove a directory tree and ignore missing files."""
    shutil.rmtree(path, ignore_errors=True)


class _OwnedDirectory:
    """Hold an owned temporary directory until the last reference is released."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._finalizer = weakref.finalize(self, _cleanup_dir, path)

    def cleanup(self) -> None:
        r"""Remove the directory now if it still exists.

        Returns:
            None: This method does not return a value.

        Examples:
            >>> import tempfile
            >>> from pteval.tools.runtimes import _OwnedDirectory
            >>> owned = _OwnedDirectory(tempfile.mkdtemp())
            >>> owned.cleanup()
        """
        self._finalizer()


class ONNXRuntimeWrapper(nn.Module):
    r"""Wrap an ONNX Runtime session as a PyTorch ``nn.Module``.

    This adapter makes an ONNX model usable in :func:`get_inference_time`,
    :func:`get_throughput`, :func:`evaluate_models`, and
    :func:`compare_runtimes`. :attr:`_pteval_size_bytes` stores the size of
    the ``.onnx`` file on disk, so :func:`get_size` reports the artifact size
    instead of zero. :meth:`to` is a no-op because the ONNX Runtime session
    keeps its own execution provider.

    On CUDA devices the wrapper uses ``io_binding`` to bind input and output
    buffers on the GPU. This avoids per-call host copies. If the model has a
    dynamic output shape, the output falls back to a CPU binding, issues a
    ``RuntimeWarning``, and sets :attr:`dynamic_shape_fallback` to ``True``.
    ``io_binding`` cannot bind ``torch.bfloat16`` buffers and raises
    ``TypeError``. Only the first ONNX output is returned; a
    ``RuntimeWarning`` is issued at construction when the model has more than
    one output.

    You can wrap an existing ``.onnx`` file, or pass a PyTorch model and a
    sample input. In the second case the model is exported to ONNX. If
    ``onnx_path`` is given, the export writes that file. Otherwise the export
    uses a temporary directory owned by the wrapper. :meth:`close`, the
    context manager, or garbage collection removes that directory.

    Args:
        model (Union[nn.Module, str, os.PathLike]): Path to an existing
            ``.onnx`` file, or an ``nn.Module`` to export. Defaults to
            ``None``.
        inputs (Any, optional): Sample input used for export when ``model`` is
            an ``nn.Module``. Supports a tensor, mapping, list, or tuple.
            Defaults to ``None``.
        onnx_path (Union[str, os.PathLike], optional): Output path for an
            exported model. Defaults to ``None``.
        device (Union[str, torch.device], optional): Device for the session.
            CUDA uses ``CUDAExecutionProvider``; CPU, MPS, and XPU use
            ``CPUExecutionProvider``. Defaults to ``'cpu'``.
        onnx_opset_version (int, optional): ONNX opset for export. Defaults
            to ``None``.

    Raises:
        FileNotFoundError: If the ONNX file does not exist.
        ImportError: If ``onnxruntime`` or a needed export package is not
            installed.
        RuntimeError: If CUDA is requested but ``CUDAExecutionProvider`` is
            not available, or if export fails.
        ValueError: If no source model or path is given.

    Examples:
        >>> import torch
        >>> import torch.nn as nn
        >>> model = nn.Linear(4, 2)
        >>> wrapper = ONNXRuntimeWrapper(model, torch.randn(1, 4))  # doctest: +SKIP
        >>> output = wrapper(torch.randn(1, 4))  # doctest: +SKIP
        >>> output.shape  # doctest: +SKIP
        torch.Size([1, 2])
        >>> wrapper.close()  # doctest: +SKIP
    """

    def __init__(
        self,
        model: Any = None,
        inputs: Any = None,
        onnx_path: Optional[Union[str, os.PathLike]] = None,
        device: Union[str, torch.device] = "cpu",
        onnx_opset_version: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._tmpdir: Optional[str] = None
        self._finalizer: Optional[weakref.finalize] = None
        self._shared_owner: Optional[_OwnedDirectory] = None
        if isinstance(model, (str, os.PathLike)):
            if onnx_path is None:
                onnx_path = os.fspath(model)
            model = None
        ort = _require_onnxruntime()
        if model is not None:
            if inputs is None:
                raise ValueError("inputs are required to export a model to ONNX.")
            if onnx_path is None:
                self._tmpdir = tempfile.mkdtemp(prefix="pteval_onnx_")
                self._finalizer = weakref.finalize(
                    self, _cleanup_dir, self._tmpdir
                )
                onnx_path = os.path.join(self._tmpdir, "model.onnx")
            else:
                onnx_path = os.fspath(onnx_path)
            _export_onnx(model, inputs, onnx_path, onnx_opset_version)
        elif onnx_path is not None:
            onnx_path = os.fspath(onnx_path)
        else:
            raise ValueError(
                "Provide an onnx_path, or a model and inputs to export."
            )
        self.onnx_path = onnx_path
        if not os.path.isfile(self.onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        self._pteval_size_bytes = os.path.getsize(self.onnx_path)
        self._device = torch.device(str(device).lower())
        if self._device.type == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError(
                    "ONNX Runtime CUDAExecutionProvider is not available. "
                    "Install onnxruntime-gpu to run ONNX models on CUDA."
                )
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            device_id = (
                self._device.index
                if self._device.index is not None
                else torch.cuda.current_device()
            )
            provider_options: Optional[List[Dict[str, Any]]] = [
                {"device_id": device_id},
                {},
            ]
        else:
            providers = ["CPUExecutionProvider"]
            provider_options = None
        session_kwargs: Dict[str, Any] = {"providers": providers}
        if provider_options is not None:
            session_kwargs["provider_options"] = provider_options
        self.session = ort.InferenceSession(self.onnx_path, **session_kwargs)
        self._output_infos = list(self.session.get_outputs())
        self._input_names = [item.name for item in self.session.get_inputs()]
        self._output_names = [item.name for item in self._output_infos]
        self.dynamic_shape_fallback = False
        self._dynamic_shape_fallback_warned = False
        self._io_output_cache: Optional[Dict[str, Any]] = None
        if len(self._output_infos) > 1:
            warnings.warn(
                f"ONNX model has {len(self._output_infos)} outputs; "
                "ONNXRuntimeWrapper returns only the first output "
                f"'{self._output_names[0]}'.",
                RuntimeWarning,
                stacklevel=2,
            )

    def to(self, *args: Any, **kwargs: Any) -> ONNXRuntimeWrapper:
        """Keep the ONNX Runtime session bound to its provider.

        Returns:
            ONNXRuntimeWrapper: This wrapper.

        Examples:
            >>> wrapper = ONNXRuntimeWrapper("model.onnx", device="cpu")  # doctest: +SKIP
            >>> wrapper.to("cuda") is wrapper  # doctest: +SKIP
            True
        """
        return self

    def close(self) -> None:
        """Release this wrapper's reference to a managed temporary directory.

        Returns:
            None: This method does not return a value.

        Examples:
            >>> wrapper = ONNXRuntimeWrapper("model.onnx", device="cpu")  # doctest: +SKIP
            >>> wrapper.close()  # doctest: +SKIP
        """
        self._shared_owner = None
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None
        self._tmpdir = None
        self._io_output_cache = None

    def __enter__(self) -> ONNXRuntimeWrapper:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    def _forward_io_binding(
        self, tensors: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        import numpy as np

        if self._device.index is not None:
            device_id = self._device.index
        elif self._device.type == "cuda":
            device_id = torch.cuda.current_device()
        else:
            device_id = 0
        io_binding = self.session.io_binding()
        bound_inputs = []
        input_signature: List[Any] = []
        for name, tensor in tensors.items():
            if tensor.device != self._device or not tensor.is_contiguous():
                tensor = tensor.to(self._device).contiguous()
            bound_inputs.append(tensor)
            input_signature.append(
                (name, tuple(int(dim) for dim in tensor.shape), tensor.dtype, tensor.data_ptr())
            )
            io_binding.bind_input(
                name=name,
                device_type="cuda",
                device_id=device_id,
                element_type=_torch_to_numpy_dtype(np, tensor.dtype),
                shape=tuple(int(dim) for dim in tensor.shape),
                buffer_ptr=tensor.data_ptr(),
            )
        io_binding.synchronize_inputs()
        out_info = self._output_infos[0]
        out_shape = list(out_info.shape)
        static_shape = bool(out_shape) and all(
            isinstance(dim, int) and dim > 0 for dim in out_shape
        )
        if static_shape:
            out_dtype = _onnx_type_to_torch_dtype(out_info.type)
            shape_tuple = tuple(int(dim) for dim in out_shape)
            # Always allocate a fresh buffer. ``torch.empty`` reuses the
            # caching allocator, so this avoids a device-to-device copy inside
            # the timed call while keeping prior outputs unaliased.
            out_tensor = torch.empty(
                shape_tuple, dtype=out_dtype, device=self._device
            )
            self._io_output_cache = {
                "signature": input_signature,
                "shape": shape_tuple,
                "dtype": out_dtype,
                "device": self._device,
            }
            io_binding.bind_output(
                name=self._output_names[0],
                device_type="cuda",
                device_id=device_id,
                element_type=_onnx_type_to_numpy_dtype(np, out_info.type),
                shape=tuple(int(dim) for dim in out_shape),
                buffer_ptr=out_tensor.data_ptr(),
            )
            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
            self.session.run_with_iobinding(io_binding)
            io_binding.synchronize_outputs()
            return out_tensor
        if not self._dynamic_shape_fallback_warned:
            warnings.warn(
                "ONNX output shape is dynamic; CUDA io_binding copies "
                "outputs through CPU inside the timed call.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._dynamic_shape_fallback_warned = True
        self.dynamic_shape_fallback = True
        io_binding.bind_output(name=self._output_names[0])
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        self.session.run_with_iobinding(io_binding)
        io_binding.synchronize_outputs()
        outputs = io_binding.copy_outputs_to_cpu()
        return torch.from_numpy(np.asarray(outputs[0])).to(self._device)

    def forward(self, x: Any = None, **kwargs: Any) -> torch.Tensor:
        r"""Run the ONNX Runtime session on ``x``.

        Args:
            x (Any): Tensor, mapping, or tuple/list of input tensors. Mapping
                keys that match ONNX input names are matched by name; other
                structures are matched by order. When ``x`` is ``None``,
                keyword arguments are used as a mapping input.
            **kwargs (Any): Keyword input tensors used as a mapping when ``x``
                is ``None``. Giving both ``x`` and keyword inputs raises
                ``TypeError``.

        Returns:
            torch.Tensor: The first ONNX output as a PyTorch tensor. When the
            model has more than one output, the other outputs are not
            returned; a ``RuntimeWarning`` reports this at construction.

        Raises:
            TypeError: If the input type is not supported or both positional
                and keyword inputs are given.
            ValueError: If the number of input tensors does not match the
                ONNX model.

        Examples:
            >>> wrapper = ONNXRuntimeWrapper("model.onnx", device="cpu")  # doctest: +SKIP
            >>> output = wrapper.forward(torch.randn(1, 4))  # doctest: +SKIP
            >>> output.shape[0]  # doctest: +SKIP
            1
        """
        if x is None:
            if not kwargs:
                raise TypeError("forward() requires an input.")
            x = kwargs
        elif kwargs:
            raise TypeError(
                "forward() accepts one positional input or keyword inputs, not both."
            )
        tensors = _flatten_inputs(x, self._input_names)
        if self._device.type == "cuda":
            return self._forward_io_binding(tensors)
        ort_inputs = {
            name: tensor.detach().cpu().contiguous().numpy()
            for name, tensor in tensors.items()
        }
        outputs = self.session.run(self._output_names, ort_inputs)
        return torch.from_numpy(outputs[0])


def _prepare_onnx_inputs(inputs: Any) -> Any:
    if isinstance(inputs, torch.Tensor):
        return "tensor", [], [inputs]
    if isinstance(inputs, Mapping):
        keys = []
        tensors = []
        for key, value in inputs.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    "ONNX export supports mappings of tensors only, got "
                    f"{type(value).__name__} for key '{key}'."
                )
            keys.append(str(key))
            tensors.append(value)
        if not tensors:
            raise ValueError("inputs must contain at least one tensor.")
        return "mapping", keys, tensors
    if isinstance(inputs, (list, tuple)):
        if not inputs or not all(isinstance(item, torch.Tensor) for item in inputs):
            raise TypeError(
                "ONNX export supports lists or tuples of tensors only."
            )
        kind = "list" if isinstance(inputs, list) else "tuple"
        return kind, [], list(inputs)
    raise TypeError(
        "ONNX export supports tensors, mappings of tensors, and lists or tuples "
        f"of tensors, got {type(inputs).__name__}."
    )


def _export_onnx(
    model: nn.Module,
    inputs: Any,
    path: str,
    onnx_opset_version: Optional[int] = None,
) -> None:
    _require_onnx()
    kind, keys, tensors = _prepare_onnx_inputs(inputs)
    cpu_tensors = [tensor.detach().cpu().contiguous() for tensor in tensors]
    adapter = _ONNXInputAdapter(copy.deepcopy(model).cpu().eval(), kind, keys)
    if kind == "mapping":
        input_names = keys
    else:
        input_names = [f"input_{index}" for index in range(len(cpu_tensors))]
    export_kwargs: Dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["output_0"],
        "do_constant_folding": True,
    }
    if onnx_opset_version is not None:
        export_kwargs["opset_version"] = int(onnx_opset_version)
    try:
        export_parameters = inspect.signature(torch.onnx.export).parameters
    except (TypeError, ValueError):
        export_parameters = {}
    if "dynamo" in export_parameters:
        export_kwargs["dynamo"] = False
    try:
        with torch.no_grad():
            torch.onnx.export(adapter, tuple(cpu_tensors), path, **export_kwargs)
    except Exception as exc:
        raise RuntimeError(f"ONNX export failed: {exc}") from exc


def _quantize_torch_dynamic(model: nn.Module) -> nn.Module:
    ao = getattr(torch, "ao", None)
    quant = getattr(ao, "quantization", None) if ao is not None else None
    if quant is None:
        quant = getattr(torch, "quantization", None)
    if quant is None or not hasattr(quant, "quantize_dynamic"):
        raise RuntimeError(
            "This PyTorch version has no torch.ao.quantization.quantize_dynamic."
        )
    try:
        return quant.quantize_dynamic(
            copy.deepcopy(model).cpu().eval(),
            {nn.Linear, nn.LSTM},
            dtype=torch.qint8,
        )
    except Exception as exc:
        raise RuntimeError(
            f"PyTorch dynamic INT8 quantization failed: {exc}"
        ) from exc


def _is_conv_heavy(model: nn.Module) -> bool:
    """Return True when ``Conv2d`` layers hold more parameters than linear layers."""
    conv_params = 0
    linear_params = 0
    has_conv = False
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            has_conv = True
            conv_params += sum(
                param.numel() for param in module.parameters(recurse=False)
            )
        elif isinstance(module, nn.Linear):
            linear_params += sum(
                param.numel() for param in module.parameters(recurse=False)
            )
    return has_conv and conv_params > linear_params


def _quantize_onnx_model(src_path: str, dst_path: str) -> None:
    _require_onnxruntime()
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise ImportError(
            "ONNX Runtime quantization is not available in this build. "
            "Install onnx and onnxruntime."
        ) from exc
    try:
        quantize_dynamic(
            model_input=src_path,
            model_output=dst_path,
            weight_type=QuantType.QInt8,
        )
    except Exception as exc:
        raise RuntimeError(
            f"ONNX Runtime dynamic INT8 quantization failed: {exc}"
        ) from exc


def _torchscript_builders() -> tuple[Any, Any]:
    """Return the TorchScript ``script`` and ``trace`` builders.

    PyTorch 2.16 removed ``script`` and ``trace`` from the public ``torch.jit``
    namespace, so a missing attribute means the running PyTorch cannot build
    TorchScript modules.

    Returns:
        tuple[Any, Any]: The ``torch.jit.script`` and ``torch.jit.trace``
        functions.

    Raises:
        RuntimeError: If the running PyTorch does not ship TorchScript.

    Examples:
        >>> script, trace = _torchscript_builders()  # doctest: +SKIP
    """
    script = getattr(torch.jit, "script", None)
    trace = getattr(torch.jit, "trace", None)
    if script is None or trace is None:
        raise RuntimeError(
            "TorchScript is not available in PyTorch "
            f"{torch.__version__}: torch.jit.script and torch.jit.trace were "
            "removed in PyTorch 2.16. Use the 'eager' or 'compile' runtime "
            "instead, or install PyTorch 2.15 or older."
        )
    return script, trace


def _build_torchscript_variant(
    baseline: nn.Module, inputs: Any, device: torch.device
) -> nn.Module:
    """Create a TorchScript copy with scripting and a tracing fallback."""
    script, trace = _torchscript_builders()
    if isinstance(inputs, Mapping):
        raise TypeError(
            "TorchScript variants need a tensor or a tuple of tensors as inputs."
        )
    sample = push_to_device(inputs, device)
    call_args = tuple(sample) if isinstance(sample, (list, tuple)) else (sample,)
    unwrap_wrapper = (
        isinstance(baseline, model_wrapper) and baseline.tokenizer is None
    )
    target = baseline.model if unwrap_wrapper else baseline
    scripted_model = copy.deepcopy(target).eval().to(device)
    try:
        scripted = script(scripted_model)
        with torch.no_grad():
            scripted(*call_args)
        scripted.eval()
        built: nn.Module = scripted
    except Exception:
        traced_model = copy.deepcopy(target).eval().to(device)
        trace_inputs = call_args[0] if len(call_args) == 1 else call_args
        with torch.no_grad():
            traced = trace(traced_model, trace_inputs)
        traced.eval()
        built = traced
    if isinstance(baseline, model_wrapper) and unwrap_wrapper:
        built = model_wrapper(
            built,
            unpack_inputs=baseline.unpack_inputs,
            call_generate_attr=baseline.call_generate_attr,
            model_args=baseline.model_args,
            tokenizer=baseline.tokenizer,
            tokenizer_args=baseline.tokenizer_args,
            unpack_positional=baseline.unpack_positional,
        )
    return built


def build_runtime_variants(
    model: nn.Module,
    inputs: Any = None,
    runtimes: Iterable[str] = ("eager", "compile", "amp", "onnx"),
    device: Union[str, torch.device] = "cpu",
    compile_mode: str = "default",
    compile_backend: str = "inductor",
    amp_dtype: Optional[torch.dtype] = None,
    onnx_dir: Optional[Union[str, os.PathLike]] = None,
    onnx_opset_version: Optional[int] = None,
    setup_times_out: Optional[Dict[str, float]] = None,
) -> Dict[str, nn.Module]:
    r"""Build runtime variants of one model without mutating the caller model.

    Each variant is a deep copy of the input model, so the original model keeps
    its weights, mode, and device. Supported runtime names are:

    - ``'eager'``: FP32 baseline copy.
    - ``'compile'``: ``torch.compile`` copy. Needs PyTorch >= 2.0.
    - ``'torchscript'``: TorchScript copy made with ``torch.jit.script`` and
      a ``torch.jit.trace`` fallback. Needs a sample input. Needs PyTorch 2.15
      or older, because PyTorch 2.16 removed both APIs.
    - ``'amp'``: copy that runs inside ``torch.autocast`` with ``amp_dtype``.
    - ``'fp16'``: autocast with ``torch.float16`` (CUDA and MPS).
    - ``'bf16'``: autocast with ``torch.bfloat16``.
    - ``'int8'``: dynamic INT8 quantization (CPU only). Models with more
      ``Conv2d`` parameters than ``Linear`` parameters use ONNX Runtime
      quantization when ``onnx`` and ``onnxruntime`` are installed and
      ``'onnx_int8'`` is not also requested; other models use PyTorch
      ``quantize_dynamic``. Requesting both ``'int8'`` and ``'onnx_int8'``
      compares the PyTorch and ONNX Runtime quantized engines.
    - ``'onnx'``: FP32 ONNX export in :class:`ONNXRuntimeWrapper`.
    - ``'onnx_int8'``: dynamic INT8 ONNX export in
      :class:`ONNXRuntimeWrapper`.

    ONNX exports are written to ``onnx_dir`` when given. If ``onnx_dir`` is
    ``None``, a temporary directory is created and kept alive by the returned
    wrapper objects.

    Args:
        model (nn.Module): Model to copy and convert.
        inputs (Any, optional): Sample input for ONNX export and TorchScript.
            Required when ``runtimes`` contains ``'torchscript'``, ``'onnx'``,
            or ``'onnx_int8'``. ONNX accepts a tensor, a mapping of tensors,
            or a list or tuple of tensors. TorchScript accepts a tensor or a
            tuple of tensors. Defaults to ``None``.
        runtimes (Iterable[str], optional): Runtime names to build. Defaults
            to ``('eager', 'compile', 'amp', 'onnx')``.
        device (Union[str, torch.device], optional): Target device for the
            variants. Defaults to ``'cpu'``.
        compile_mode (str, optional): ``mode`` passed to ``torch.compile``.
            Defaults to ``'default'``.
        compile_backend (str, optional): ``backend`` passed to
            ``torch.compile``. Defaults to ``'inductor'``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype for ``'amp'``.
            Defaults to ``None`` (autocast default).
        onnx_dir (Union[str, os.PathLike], optional): Directory for exported
            ONNX files. Defaults to ``None``.
        onnx_opset_version (int, optional): ONNX opset version for export.
            Defaults to ``None`` (PyTorch default).
        setup_times_out (Dict[str, float], optional): Mapping filled with the
            wall-clock build time in milliseconds of each requested runtime.
            The ONNX export and dynamic quantization run once, and their
            durations are charged to every ONNX-derived runtime that actually
            instantiates ONNXRuntimeWrapper (``'onnx'``, ``'onnx_int8'``, and
            ORT-backed ``'int8'``), so the reported overhead does not depend on
            runtime order. PyTorch ``int8`` fallback is not charged ONNX setup
            costs. Defaults to ``None`` (no timing).

    Returns:
        Dict[str, nn.Module]: Runtime name to model variant. The return type
        does not change when ``setup_times_out`` is given.

    Raises:
        ValueError: If ``runtimes`` is empty, has duplicates or unknown names,
            if ONNX export or TorchScript has no ``inputs``, if ``'int8'`` is
            used on a non-CPU device, or if the model and inputs do not match.
        ImportError: If ``onnx`` or ``onnxruntime`` is needed but not
            installed.
        RuntimeError: If ``torch.compile`` or a requested backend is not
            available, or if export or quantization fails.

    Examples:
        >>> model = nn.Linear(4, 2)
        >>> variants = build_runtime_variants(
        ...     model, torch.randn(1, 4), runtimes=("eager", "int8")
        ... )
        >>> sorted(variants)
        ['eager', 'int8']
    """
    if isinstance(runtimes, str):
        runtime_list = [runtimes]
    else:
        runtime_list = list(runtimes)
    if not runtime_list:
        raise ValueError("runtimes must contain at least one runtime name.")
    unknown = [name for name in runtime_list if name not in _SUPPORTED_RUNTIMES]
    if unknown:
        raise ValueError(
            f"Unknown runtime(s): {', '.join(str(name) for name in unknown)}. "
            f"Supported: {', '.join(_SUPPORTED_RUNTIMES)}."
        )
    if len(set(runtime_list)) != len(runtime_list):
        raise ValueError("runtimes must not contain duplicates.")

    torch_dev = _validate_device(device)
    if "int8" in runtime_list and torch_dev.type != "cpu":
        raise ValueError(
            "The PyTorch 'int8' variant runs on CPU only. "
            "Use device='cpu', or use 'onnx_int8' on other devices."
        )

    norm_models = model_handler(model)
    if not norm_models:
        raise ValueError("No valid model to build runtime variants.")
    if inputs is not None:
        norm_inputs = input_handler(norm_models, inputs, auto_unpacking=True)
        if "model_1" not in norm_models:
            raise ValueError("No valid model and input pair to build variants.")
        base_input = norm_inputs["model_1"]
    else:
        base_input = None
    base_model = norm_models["model_1"]
    baseline = copy.deepcopy(base_model).eval()

    wants_onnx = any(name in runtime_list for name in ("onnx", "onnx_int8"))
    use_ort_for_int8 = (
        "int8" in runtime_list
        and "onnx_int8" not in runtime_list
        and base_input is not None
        and _is_conv_heavy(baseline)
        and find_spec("onnx") is not None
        and find_spec("onnxruntime") is not None
    )
    needs_onnx = wants_onnx or use_ort_for_int8
    if wants_onnx and inputs is None:
        raise ValueError(
            "inputs are required to build ONNX runtime variants."
        )
    if "torchscript" in runtime_list and inputs is None:
        raise ValueError(
            "inputs are required to build TorchScript runtime variants."
        )

    owned_dir: Optional[_OwnedDirectory] = None
    variants: Dict[str, nn.Module] = {}
    try:
        work_dir = os.fspath(onnx_dir) if onnx_dir is not None else None
        if needs_onnx and work_dir is None:
            owned_dir = _OwnedDirectory(tempfile.mkdtemp(prefix="pteval_onnx_"))
            work_dir = owned_dir.path
        if work_dir is not None and needs_onnx:
            os.makedirs(work_dir, exist_ok=True)

        onnx_fp32_path: Optional[str] = None
        onnx_int8_path: Optional[str] = None
        onnx_export_ms = 0.0
        onnx_quant_ms = 0.0

        def _ensure_onnx_fp32() -> str:
            nonlocal onnx_fp32_path, onnx_export_ms
            if onnx_fp32_path is None:
                onnx_fp32_path = os.path.join(work_dir, "model.onnx")
                export_start = time.perf_counter()
                _export_onnx(
                    baseline, base_input, onnx_fp32_path, onnx_opset_version
                )
                onnx_export_ms = (
                    time.perf_counter() - export_start
                ) * 1000.0
            return onnx_fp32_path

        def _ensure_onnx_int8() -> str:
            nonlocal onnx_int8_path, onnx_quant_ms
            if onnx_int8_path is None:
                onnx_int8_path = os.path.join(work_dir, "model_int8.onnx")
                fp32_path = _ensure_onnx_fp32()
                quant_start = time.perf_counter()
                _quantize_onnx_model(fp32_path, onnx_int8_path)
                onnx_quant_ms = (
                    time.perf_counter() - quant_start
                ) * 1000.0
            return onnx_int8_path

        def _register_cleanup(
            wrapper: ONNXRuntimeWrapper,
        ) -> ONNXRuntimeWrapper:
            if owned_dir is not None:
                wrapper._shared_owner = owned_dir
            return wrapper

        runtime_onnx_usage: Dict[str, Optional[str]] = {}
        for runtime in runtime_list:
            setup_start = time.perf_counter()
            export_before = onnx_export_ms
            quant_before = onnx_quant_ms
            if runtime == "eager":
                variants[runtime] = copy.deepcopy(baseline)
            elif runtime == "compile":
                compile_fn = _require_torch_compile()
                dynamo = getattr(torch, "_dynamo", None)
                if dynamo is not None and callable(
                    getattr(dynamo, "reset", None)
                ):
                    dynamo.reset()
                try:
                    compiled = compile_fn(
                        copy.deepcopy(baseline),
                        mode=compile_mode,
                        backend=compile_backend,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"torch.compile failed for mode '{compile_mode}' and "
                        f"backend '{compile_backend}': {exc}"
                    ) from exc
                variants[runtime] = _KeywordAdapter(compiled).eval()
            elif runtime == "torchscript":
                try:
                    variants[runtime] = _build_torchscript_variant(
                        baseline, base_input, torch_dev
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"TorchScript scripting and tracing failed: {exc}"
                    ) from exc
            elif runtime in ("amp", "fp16", "bf16"):
                if runtime == "amp":
                    resolved_dtype = amp_dtype
                elif runtime == "fp16":
                    resolved_dtype = torch.float16
                else:
                    resolved_dtype = torch.bfloat16
                variants[runtime] = _AutocastWrapper(
                    copy.deepcopy(baseline), torch_dev.type, resolved_dtype
                ).eval()
            elif runtime == "int8":
                if use_ort_for_int8:
                    try:
                        wrapper = ONNXRuntimeWrapper(
                            _ensure_onnx_int8(), device="cpu"
                        )
                    except Exception:
                        variants[runtime] = _quantize_torch_dynamic(baseline)
                    else:
                        variants[runtime] = _register_cleanup(wrapper)
                        runtime_onnx_usage[runtime] = "int8"
                else:
                    variants[runtime] = _quantize_torch_dynamic(baseline)
            else:
                if runtime == "onnx":
                    wrapper = ONNXRuntimeWrapper(
                        _ensure_onnx_fp32(), device=str(torch_dev)
                    )
                    runtime_onnx_usage[runtime] = "fp32"
                else:
                    wrapper = ONNXRuntimeWrapper(
                        _ensure_onnx_int8(), device=str(torch_dev)
                    )
                    runtime_onnx_usage[runtime] = "int8"
                variants[runtime] = _register_cleanup(wrapper)
            if setup_times_out is not None:
                own_export_ms = onnx_export_ms - export_before
                own_quant_ms = onnx_quant_ms - quant_before
                setup_times_out[runtime] = (
                    (time.perf_counter() - setup_start) * 1000.0
                    - own_export_ms
                    - own_quant_ms
                )
        if setup_times_out is not None:
            for name, usage in runtime_onnx_usage.items():
                if name not in setup_times_out or usage is None:
                    continue
                overhead_ms = onnx_export_ms
                if usage == "int8":
                    overhead_ms += onnx_quant_ms
                setup_times_out[name] = (
                    max(0.0, setup_times_out[name]) + overhead_ms
                )
    except BaseException:
        if owned_dir is not None:
            owned_dir.cleanup()
        raise

    return variants


def _extract_primary_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("logits", "last_hidden_state"):
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    if isinstance(output, (tuple, list)) and output:
        return _extract_primary_tensor(output[0])
    if isinstance(output, Mapping) and output:
        return _extract_primary_tensor(next(iter(output.values())))
    raise TypeError(
        f"Cannot extract a tensor from output of type {type(output).__name__}."
    )


def _compute_drift(
    reference: torch.Tensor, candidate: torch.Tensor
) -> Dict[str, float]:
    if reference.shape != candidate.shape:
        raise ValueError(
            "Output shape mismatch between reference "
            f"{tuple(reference.shape)} and candidate {tuple(candidate.shape)}."
        )
    ref = reference.detach().to(device="cpu", dtype=torch.float64)
    cand = candidate.detach().to(device="cpu", dtype=torch.float64)
    ref_flat = ref.reshape(-1)
    cand_flat = cand.reshape(-1)
    nonfinite_count = int((~torch.isfinite(cand_flat)).sum().item())
    if ref_flat.numel() == 0:
        max_abs = 0.0
        mean_abs = 0.0
        cosine = 1.0
        rel_l2_err = 0.0
    else:
        diff = (ref_flat - cand_flat).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        ref_norm = torch.norm(ref_flat).item()
        cand_norm = torch.norm(cand_flat).item()
        diff_norm = torch.norm(ref_flat - cand_flat).item()
        if ref_norm == 0.0:
            rel_l2_err = 0.0 if diff_norm == 0.0 else float("inf")
            cosine = 1.0 if cand_norm == 0.0 else 0.0
        else:
            rel_l2_err = diff_norm / ref_norm
            cosine = (
                0.0
                if cand_norm == 0.0
                else torch.dot(ref_flat, cand_flat).item() / (ref_norm * cand_norm)
            )
            cosine = max(-1.0, min(1.0, cosine))
    result = {
        "max_abs_err": float(max_abs),
        "mean_abs_err": float(mean_abs),
        "cosine_sim": float(cosine),
        "rel_l2_err": float(rel_l2_err),
        "nonfinite_count": nonfinite_count,
    }
    if ref.ndim >= 2 and ref.shape[-1] >= 2 and ref_flat.numel() > 0:
        top1_match = (
            (ref.argmax(dim=-1) == cand.argmax(dim=-1))
            .to(torch.float64)
            .mean()
            .item()
        )
        result["top1_match"] = float(top1_match)
    return result


def get_output_drift(
    reference: nn.Module,
    candidates: Union[nn.Module, Iterable[nn.Module], Dict[str, nn.Module]],
    inputs: Any,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Dict[str, float]]:
    r"""Compare candidate outputs against a reference model output.

    Both outputs are moved to CPU ``float64`` and compared elementwise. The
    primary tensor is extracted from a tensor, an object with a ``logits`` or
    ``last_hidden_state`` attribute, the first item of a tuple or list, or the
    first value of a mapping.

    Args:
        reference (nn.Module): Reference model, usually the FP32 eager model.
        candidates (Union[nn.Module, Iterable[nn.Module], Dict[str, nn.Module]]):
            One candidate model, a list of models, or a dictionary of named
            models.
        inputs (Any): Input for the reference and the candidates. The same
            structure is used for every model. If it is a mapping whose keys
            are all candidate names, each model receives its own value.
            Hugging Face style mappings, for example with ``input_ids``, are
            unpacked through :func:`pteval.utils.input_handler`, which wraps
            compatible models.
        device (Union[str, torch.device], optional): Device for the forward
            passes. Defaults to ``'cpu'``.

    Returns:
        Dict[str, Dict[str, float]]: Candidate name to ``max_abs_err``,
        ``mean_abs_err``, ``cosine_sim``, ``rel_l2_err`` (normalized L2
        error), ``nonfinite_count`` (NaN/Inf elements in the candidate
        output), and, for outputs with ``ndim >= 2`` and ``shape[-1] >= 2``,
        ``top1_match`` (fraction of matching ``argmax`` labels). Single-logit
        outputs with ``shape[-1] == 1`` omit ``top1_match`` because ``argmax``
        is always zero.

    Raises:
        TypeError: If an output has no extractable tensor.
        ValueError: If a candidate output shape differs from the reference.
        RuntimeError: If the selected device is not available.

    Examples:
        >>> ref = nn.Linear(4, 2)
        >>> drift = get_output_drift(
        ...     ref, {"copy": nn.Linear(4, 2)}, torch.randn(1, 4)
        ... )
        >>> "copy" in drift
        True
    """
    torch_dev = _validate_device(device)
    cand_map = model_handler(candidates)
    if not cand_map:
        raise ValueError("No valid candidate models to compare.")

    per_model_inputs = (
        isinstance(inputs, Mapping)
        and inputs
        and all(key in cand_map for key in inputs)
    )
    reference_input = inputs
    candidate_inputs: Optional[Dict[str, Any]] = None
    all_models: Dict[str, nn.Module] = {
        "__reference__": reference,
        **cand_map,
    }
    if per_model_inputs:
        missing = [name for name in cand_map if name not in inputs]
        if missing:
            raise ValueError(
                "Per-model inputs must include every candidate name; "
                f"missing: {', '.join(str(name) for name in missing)}."
            )
        first_name = next(iter(cand_map))
        reference_input = inputs.get("eager", inputs[first_name])
        candidate_inputs = {name: inputs[name] for name in cand_map}
    if isinstance(inputs, Mapping):
        shared_mapping = not per_model_inputs
        hf_keys = {
            "input_ids",
            "attention_mask",
            "token_type_ids",
            "position_ids",
            "inputs_embeds",
            "pixel_values",
            "input_features",
        }
        unpacking_wrapper = any(
            isinstance(model_obj, model_wrapper)
            and (
                bool(getattr(model_obj, "unpack_inputs", False))
                or bool(getattr(model_obj, "unpack_positional", False))
            )
            for model_obj in all_models.values()
        )
        if (
            not shared_mapping
            or any(key in hf_keys for key in inputs.keys())
            or not isinstance(inputs, dict)
            or unpacking_wrapper
        ):
            if shared_mapping:
                normalized_inputs = input_handler(
                    all_models, inputs, auto_unpacking=True
                )
            else:
                normalized_inputs = input_handler(
                    all_models,
                    {"__reference__": reference_input, **candidate_inputs},
                    auto_unpacking=True,
                )
            reference = all_models["__reference__"]
            cand_map = {name: all_models[name] for name in cand_map}
            reference_input = normalized_inputs["__reference__"]
            candidate_inputs = {
                name: normalized_inputs[name] for name in cand_map
            }

    def _restore_model(
        model_obj: nn.Module,
        prev_training: bool,
        orig_device: Any,
    ) -> None:
        if orig_device is not None:
            try:
                model_obj.to(orig_device)
            except RuntimeError as restore_err:
                if classify_pt_error(restore_err) == "OutOfMem":
                    warnings.warn(
                        "Could not restore a model after output drift "
                        f"comparison to {orig_device} due to CUDA OOM; "
                        "left on CPU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    model_obj.cpu()
                else:
                    raise
        model_obj.train(prev_training)

    def _run_single(
        model_obj: nn.Module, model_input: Any
    ) -> torch.Tensor:
        prev_training = model_obj.training
        orig_device = get_model_device(model_obj)
        try:
            model_obj.to(torch_dev)
            model_obj.eval()
            model_inp = push_to_device(model_input, torch_dev)
            try:
                with _inference_mode_ctx():
                    return (
                        _extract_primary_tensor(model_obj(model_inp))
                        .detach()
                        .cpu()
                    )
            finally:
                del model_inp
        finally:
            _restore_model(model_obj, prev_training, orig_device)
            if torch_dev.type == "cuda":
                torch.cuda.empty_cache()

    try:
        ref_tensor = _run_single(reference, reference_input)
        drift: Dict[str, Dict[str, float]] = {}
        for name, candidate in cand_map.items():
            cand_input = (
                inputs if candidate_inputs is None else candidate_inputs[name]
            )
            cand_tensor = _run_single(candidate, cand_input)
            drift[name] = _compute_drift(ref_tensor, cand_tensor)
        return drift
    finally:
        if torch_dev.type == "cuda":
            torch.cuda.empty_cache()


def _format_value(value: Any, precision: int) -> str:
    if isinstance(value, float) and math.isfinite(value):
        return str(round(value, precision))
    return str(value)


@auto_update_defaults
def compare_runtimes(
    model: nn.Module,
    inputs: Any,
    runtimes: Iterable[str] = ("eager", "compile", "amp", "onnx"),
    device: Union[str, torch.device] = "cpu",
    frequency: int = 50,
    skip_first: int = 10,
    skip_last: int = 2,
    z_scores_t: float = 2.5,
    precision: int = tools_cfg.precision,
    compile_mode: str = "default",
    compile_backend: str = "inductor",
    amp_dtype: Optional[torch.dtype] = None,
    onnx_opset_version: Optional[int] = None,
    include_percentiles: bool = True,
    include_throughput: bool = True,
    include_environment: bool = False,
    compute_significance: bool = False,
    alpha: float = 0.05,
    include_latex_comments: bool = False,
    export_format: Optional[str] = None,
    export_path: Optional[str] = None,
    fancy_print: bool = tools_cfg.fancy_print,
    adaptive: bool = False,
    tol: float = 0.01,
    min_runs: int = 15,
    max_runs: int = 500,
    warmup_window: int = 5,
    min_warmup: int = 5,
    max_warmup: int = 50,
    booktabs: bool = False,
    bootstrap_seed: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    r"""Benchmark and compare PyTorch runtime variants of one model.

    This function builds runtime variants with :func:`build_runtime_variants`
    and times them with :func:`evaluate_models`. All variants share the same
    inputs, warmup, cooldown, and outlier settings. One-time setup is timed
    per runtime and reported as ``compile_overhead_ms``:

    - ``'compile'``: ``torch.compile`` build time plus the first cold forward
      pass, minus the steady-state latency.
    - ``'torchscript'``: scripting or tracing build time.
    - ``'onnx'``: ONNX export and session creation plus the first cold forward
      pass, minus the steady-state latency.
    - ``'onnx_int8'``: ONNX export, dynamic quantization, and session creation
      plus the first cold forward pass, minus the steady-state latency.
    - ``'int8'``: quantization build time. When ``'int8'`` uses ONNX Runtime,
      this also includes the first cold forward pass minus the steady-state
      latency, like ``'onnx_int8'``.

    ``compile_overhead_ms`` is ``None`` for runtimes whose setup is not timed,
    when the cold run failed, or when a cold run for ``'compile'``, ``'onnx'``,
    ``'onnx_int8'``, or ORT-backed ``'int8'`` hits CUDA OOM under
    ``ignore_oom=True``. In the OOM
    case a ``RuntimeWarning`` is issued and ``compile_overhead_ms[name]``
    stays ``None``. ``breakeven_runs`` divides that overhead by the latency
    gap to ``'eager'``. Both terms use the same location estimator: the p50
    latency when ``include_percentiles=True``, or the mean latency otherwise.
    ``speedup`` is ``eager / variant`` for that same estimator. Speedup above
    1.0 means the variant is faster.

    When ``compute_significance=True``, each non-baseline runtime is compared
    with ``'eager'`` using Welch's t-test and the Mann-Whitney U test. Besides
    the unadjusted ``p_value``/``significant`` and
    ``p_value_mann_whitney``/``significant_mann_whitney`` keys, the result
    includes ``p_value_adj``, ``significant_adj``,
    ``p_value_mann_whitney_adj``, and ``significant_mann_whitney_adj`` with a
    Holm-Bonferroni correction across the compared non-baseline runtimes.

    The ``device`` sets the inference target. The ``'int8'`` variant is CPU
    only; ``'onnx_int8'`` works with ONNX Runtime on CPU and CUDA.

    Args:
        model (nn.Module): Model to compare.
        inputs (Any): Input for the model. Supports the same forms as
            :func:`evaluate_models`.
        runtimes (Iterable[str], optional): Runtime names. Must include
            ``'eager'`` as the baseline. Supported names: ``'eager'``,
            ``'compile'``, ``'torchscript'``, ``'amp'``, ``'fp16'``,
            ``'bf16'``, ``'int8'``, ``'onnx'``, and ``'onnx_int8'``. Defaults to
            ``('eager', 'compile', 'amp', 'onnx')``.
        device (Union[str, torch.device], optional): Device for inference.
            Defaults to ``'cpu'``.
        frequency (int, optional): Number of timed runs per variant. Defaults
            to ``50``.
        skip_first (int, optional): Initial runs skipped as warmup. Defaults
            to ``10``.
        skip_last (int, optional): Final runs skipped. Defaults to ``2``.
        z_scores_t (float, optional): Z-score threshold for outlier removal
            before latency statistics. The optional significance tests,
            Welch's t-test (means) and the Mann-Whitney U test
            (distributions), use all post-warmup runs without outlier
            trimming, like :func:`compare_models`. Must be ``>= 0``.
            Defaults to ``2.5``.
        precision (int, optional): Decimal places for printed and exported
            values. Defaults to ``tools_cfg.precision``.
        compile_mode (str, optional): ``mode`` for ``torch.compile``. Defaults
            to ``'default'``.
        compile_backend (str, optional): ``backend`` for ``torch.compile``.
            Defaults to ``'inductor'``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype for ``'amp'``.
            Defaults to ``None``.
        onnx_opset_version (int, optional): ONNX opset version. Defaults to
            ``None``.
        include_percentiles (bool, optional): If ``True``, include p50, p95,
            p99, confidence interval, and tail ratio columns. Defaults to
            ``True``.
        include_throughput (bool, optional): If ``True``, include throughput
            in samples per second. Defaults to ``True``.
        include_environment (bool, optional): If ``True``, add the
            :func:`pteval.tools.get_environment_info` dictionary under the
            ``"environment"`` key of the result. Defaults to ``False``.
        compute_significance (bool, optional): If ``True``, also capture raw
            latency runs from the same timing pass and run a Welch t-test and
            a Mann-Whitney U test of each runtime against ``'eager'``. Adds
            ``p_value``/``significant`` (Welch, tests means) and
            ``p_value_mann_whitney``/``significant_mann_whitney`` (tests the
            distribution, matching median speedup) dictionaries, plus
            ``p_value_adj``, ``significant_adj``,
            ``p_value_mann_whitney_adj``, and
            ``significant_mann_whitney_adj`` with a Holm-Bonferroni correction
            across the compared non-baseline runtimes, matching
            :func:`compare_models`. Defaults to ``False``.
        alpha (float, optional): Significance level for the Welch and
            Mann-Whitney U tests when ``compute_significance=True``. Defaults to
            ``0.05``.
        include_latex_comments (bool, optional): If ``True`` and
            ``export_format='latex'``, add environment metadata comments.
            Defaults to ``False``.
        export_format (str, optional): ``'csv'``, ``'markdown'``, ``'latex'``,
            or ``'json'``. JSON exports include environment metadata under
            ``"_environment"``. Defaults to ``None``.
        export_path (str, optional): File path for the exported table.
            Defaults to ``None``.
        fancy_print (bool, optional): If ``True``, print the table. Defaults
            to ``tools_cfg.fancy_print``.
        adaptive (bool, optional): If ``True``, use adaptive online warmup
            detection and bootstrap early stopping for latency timing.
            Defaults to ``False``.
        tol (float, optional): Target relative bootstrap CI half-width when
            ``adaptive=True``. Defaults to ``0.01``.
        min_runs (int, optional): Minimum steady-state runs for adaptive
            timing. Defaults to ``15``.
        max_runs (int, optional): Maximum steady-state runs for adaptive
            timing. Defaults to ``500``.
        warmup_window (int, optional): Adaptive warmup stationarity window.
            Defaults to ``5``.
        min_warmup (int, optional): Minimum adaptive warmup runs. Defaults to
            ``5``.
        max_warmup (int, optional): Maximum adaptive warmup runs. Defaults to
            ``50``.
        booktabs (bool, optional): If ``True`` and exporting LaTeX, use
            booktabs rules. Defaults to ``False``.
        bootstrap_seed (Optional[int], optional): Seed for adaptive bootstrap
            timing. If ``None``, the :func:`get_inference_time` default seed is
            used. Defaults to ``None``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, Dict[str, Any]]: Metric name to a mapping of runtime name
        to value. Includes latency statistics, ``size``, optional throughput,
        ``compile_overhead_ms`` (one-time setup in milliseconds, or ``None``
        for runtimes whose setup is not timed), ``breakeven_runs`` (the
        minimum number of steady-state runs that repays the setup overhead,
        when the variant latency is lower than eager latency), ``speedup``,
        ``max_abs_err``, ``mean_abs_err``, ``rel_l2_err``,
        ``nonfinite_count``, ``cosine_sim``, and ``top1_match`` when the
        output has two or more dimensions. ``<latency_metric>_std`` holds the
        sample standard deviation of the latency metric (``inf_cpu_std`` or
        ``inf_gpu_std``). ``n_total`` and ``n_retained`` record post-warmup and
        outlier-filtered sample counts per runtime. ``p_value`` and
        ``significant`` compare each runtime against ``'eager'`` with a Welch
        t-test, and ``p_value_mann_whitney`` and ``significant_mann_whitney``
        use a Mann-Whitney U test. ``p_value_adj``, ``significant_adj``,
        ``p_value_mann_whitney_adj``, and ``significant_mann_whitney_adj``
        hold the Holm-Bonferroni adjusted values (all are ``None`` when
        ``compute_significance=False`` or a runtime failed). When
        ``include_environment=True``, adds the ``environment`` key. When
        ``adaptive=True``, adds the ``adaptive`` key with per-runtime adaptive
        timing metadata.

    Raises:
        ValueError: If ``runtimes`` does not include ``'eager'``, if timing or
            variant arguments are invalid, or if inputs are missing.
        ImportError: If a needed ONNX package is not installed.
        RuntimeError: If a device or runtime backend is not available.

    Examples:
        >>> model = nn.Linear(4, 2)
        >>> out = compare_runtimes(
        ...     model, torch.randn(1, 4), runtimes=("eager", "amp"),
        ...     frequency=8, skip_first=2, skip_last=1, fancy_print=False,
        ... )
        >>> out["speedup"]["eager"]
        1.0
    """
    from ..integrated_evaluation import evaluate_models

    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    torch_dev = _validate_device(device)
    device_str = str(torch_dev)
    auto_unpacking = kwargs.get("auto_unpacking", tools_cfg.auto_unpacking)

    norm_models = model_handler(model)
    norm_inputs = input_handler(norm_models, inputs, auto_unpacking=auto_unpacking)
    if "model_1" not in norm_models:
        raise ValueError("No valid model and input pair to compare.")
    base_model = norm_models["model_1"]
    base_input = norm_inputs["model_1"]

    if isinstance(runtimes, str):
        runtime_list = [runtimes]
    else:
        runtime_list = list(runtimes)
    if "eager" not in runtime_list:
        raise ValueError(
            "runtimes must include 'eager' as the baseline for speedup and "
            "output drift."
        )

    latency_metric = "inf_cpu" if torch_dev.type == "cpu" else "inf_gpu"
    export_fmt = (
        normalize_export_format(export_format)
        if export_format is not None
        else None
    )
    if export_fmt is not None and export_path is None and not fancy_print:
        warnings.warn(
            "export_format is set but export_path is None and fancy_print "
            "is False, so the exported table is discarded. Provide "
            "export_path or call export_table() directly.",
            UserWarning,
            stacklevel=2,
        )
    needs_onnx = any(name in runtime_list for name in ("onnx", "onnx_int8"))
    owned_tmpdir = (
        tempfile.TemporaryDirectory(prefix="pteval_onnx_") if needs_onnx else None
    )
    variants: Dict[str, Any] = {}
    try:
        work_dir = owned_tmpdir.name if owned_tmpdir is not None else None
        setup_ms: Dict[str, float] = {}
        variants = build_runtime_variants(
            base_model,
            base_input,
            runtimes=runtime_list,
            device=torch_dev,
            compile_mode=compile_mode,
            compile_backend=compile_backend,
            amp_dtype=amp_dtype,
            onnx_dir=work_dir,
            onnx_opset_version=onnx_opset_version,
            setup_times_out=setup_ms,
        )

        compile_overhead: Dict[str, Any] = {
            name: None for name in runtime_list
        }
        cold_run_ms: Dict[str, float] = {}
        cold_runtimes = [
            name
            for name in ("compile", "onnx", "onnx_int8")
            if name in variants
        ]
        if isinstance(variants.get("int8"), ONNXRuntimeWrapper):
            cold_runtimes.append("int8")
        if cold_runtimes:
            sample_input = push_to_device(base_input, torch_dev)
            ignore_oom = kwargs.get("ignore_oom", tools_cfg.ignore_oom)
            try:
                for name in cold_runtimes:
                    variant = variants[name]
                    variant.to(torch_dev)
                    variant.eval()
                    try:
                        elapsed_s, _ = ExecutionTimer.measure_function(
                            variant,
                            sample_input,
                            cuda_sync=(torch_dev.type == "cuda"),
                            device=torch_dev,
                            inference_mode=True,
                        )
                    except RuntimeError as exc:
                        if classify_pt_error(exc) == "OutOfMem":
                            if not ignore_oom:
                                raise
                            variant.cpu()
                            torch.cuda.empty_cache()
                            warnings.warn(
                                f"The '{name}' runtime hit CUDA OOM during "
                                "the cold run; its setup overhead is set to "
                                "None.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                        else:
                            raise
                    else:
                        cold_run_ms[name] = elapsed_s * 1000.0
            finally:
                del sample_input
                if torch_dev.type != "cpu":
                    for name in cold_runtimes:
                        variant = variants[name]
                        if not isinstance(variant, ONNXRuntimeWrapper):
                            variant.cpu()
                if torch_dev.type == "cuda":
                    torch.cuda.empty_cache()

        runtime_inputs = {name: base_input for name in runtime_list}
        raw_runs: Dict[str, Any] = {}
        sample_counts: Dict[str, Any] = {}
        adaptive_meta: Optional[Dict[str, Dict[str, Any]]] = (
            {} if adaptive else None
        )
        raw = evaluate_models(
            variants,
            inputs=runtime_inputs,
            metrics=[latency_metric, "size"],
            devices=device_str,
            frequency_inference=frequency,
            skip_first_inference=skip_first,
            skip_last_inference=skip_last,
            precision=precision,
            z_scores_t=z_scores_t,
            include_throughput=include_throughput,
            include_percentiles=include_percentiles,
            inputs_auto_unpacking=auto_unpacking,
            offload_per_iter=False,
            return_raw=True,
            latency_runs_out=raw_runs if compute_significance else None,
            latency_counts_out=sample_counts,
            adaptive_inference=adaptive,
            adaptive_tol=tol,
            adaptive_min_runs=min_runs,
            adaptive_max_runs=max_runs,
            adaptive_warmup_window=warmup_window,
            adaptive_min_warmup=min_warmup,
            adaptive_max_warmup=max_warmup,
            adaptive_meta_out=adaptive_meta,
            bootstrap_seed=bootstrap_seed,
            fancy_print=False,
        )

        latency_values = raw[latency_metric]
        result: Dict[str, Dict[str, Any]] = {}

        def _stat_for(name: str) -> Optional[float]:
            item = latency_values.get(name)
            if isinstance(item, dict):
                key = "p50" if include_percentiles else "mean"
                value = item.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return float(value)
                return None
            if isinstance(item, tuple) and len(item) == 2:
                value = item[0]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return float(value)
                return None
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                return float(item)
            return None

        latency_mean: Dict[str, Any] = {}
        for name in runtime_list:
            item = latency_values.get(name, "ERROR")
            if isinstance(item, dict):
                value = item.get("mean")
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    latency_mean[name] = float(value)
                else:
                    latency_mean[name] = item
            elif isinstance(item, tuple) and len(item) == 2:
                value = item[0]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    latency_mean[name] = float(value)
                else:
                    latency_mean[name] = item
            else:
                latency_mean[name] = item
        result[latency_metric] = latency_mean
        latency_std: Dict[str, Any] = {}
        for name in runtime_list:
            item = latency_values.get(name)
            if isinstance(item, dict):
                value = item.get("std")
                latency_std[name] = (
                    float(value)
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    else None
                )
            elif isinstance(item, tuple) and len(item) == 2:
                value = item[1]
                latency_std[name] = (
                    float(value)
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    else None
                )
            else:
                latency_std[name] = None
        result[latency_metric + "_std"] = latency_std
        for key, values in raw.items():
            if key == latency_metric:
                continue
            if isinstance(values, Mapping):
                result[key] = dict(values)

        n_total: Dict[str, Any] = {}
        n_retained: Dict[str, Any] = {}
        for name in runtime_list:
            counts = sample_counts.get(name)
            if isinstance(counts, Mapping):
                n_total[name] = counts.get("n_total")
                n_retained[name] = counts.get("n_retained")
            else:
                n_total[name] = None
                n_retained[name] = None
        result["n_total"] = n_total
        result["n_retained"] = n_retained

        setup_runtimes = {
            "compile",
            "torchscript",
            "int8",
            "onnx",
            "onnx_int8",
        }
        eager_stat = _stat_for("eager")
        breakeven_runs: Dict[str, Any] = {
            name: None for name in runtime_list
        }
        for name in runtime_list:
            if name not in setup_runtimes:
                continue
            build_ms = setup_ms.get(name)
            if not isinstance(build_ms, (int, float)) or isinstance(
                build_ms, bool
            ):
                continue
            variant_stat = _stat_for(name)
            if name in cold_runtimes:
                if name not in cold_run_ms or variant_stat is None:
                    continue
                overhead = float(build_ms) + cold_run_ms[name] - variant_stat
            else:
                overhead = float(build_ms)
            compile_overhead[name] = max(0.0, overhead)
            if (
                eager_stat is not None
                and variant_stat is not None
                and eager_stat > variant_stat
            ):
                breakeven_runs[name] = int(
                    math.ceil(
                        compile_overhead[name] / (eager_stat - variant_stat)
                    )
                )
        result["compile_overhead_ms"] = compile_overhead
        result["breakeven_runs"] = breakeven_runs

        failed_runtimes = {
            name
            for name in runtime_list
            if isinstance(latency_values.get(name), str)
        }
        drift: Dict[str, Dict[str, Any]] = {}
        drift_candidates = {
            name: variants[name]
            for name in runtime_list
            if name not in failed_runtimes
        }
        if "eager" not in failed_runtimes:
            try:
                drift = get_output_drift(
                    variants["eager"],
                    drift_candidates,
                    base_input,
                    device=torch_dev,
                )
            except Exception:
                drift = {}
                for name, candidate in drift_candidates.items():
                    if name == "eager":
                        continue
                    try:
                        drift.update(
                            get_output_drift(
                                variants["eager"],
                                {name: candidate},
                                base_input,
                                device=torch_dev,
                            )
                        )
                    except Exception as exc:
                        warnings.warn(
                            f"Output drift failed for runtime '{name}': {exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        drift[name] = {}
                if "eager" in drift_candidates and "eager" not in drift:
                    try:
                        drift.update(
                            get_output_drift(
                                variants["eager"],
                                {"eager": variants["eager"]},
                                base_input,
                                device=torch_dev,
                            )
                        )
                    except Exception as exc:
                        warnings.warn(
                            "Output drift failed for runtime 'eager': "
                            f"{exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        drift["eager"] = {}
        drift_keys = set()
        for entry in drift.values():
            if isinstance(entry, Mapping):
                drift_keys.update(entry.keys())
        for drift_key in (
            "max_abs_err",
            "mean_abs_err",
            "cosine_sim",
            "rel_l2_err",
            "nonfinite_count",
            "top1_match",
        ):
            if drift_key in drift_keys:
                result[drift_key] = {
                    name: (
                        drift[name].get(drift_key)
                        if isinstance(drift.get(name), Mapping)
                        else None
                    )
                    for name in runtime_list
                }

        baseline = _stat_for("eager")
        speedup: Dict[str, Any] = {}
        for name in runtime_list:
            item = latency_values.get(name)
            if isinstance(item, str):
                speedup[name] = item
                continue
            stat = _stat_for(name)
            if baseline is None or stat is None:
                speedup[name] = None
            elif stat <= 0:
                speedup[name] = float("inf") if baseline > 0 else None
            else:
                speedup[name] = baseline / stat
        result["speedup"] = speedup

        p_values: Dict[str, Any] = {name: None for name in runtime_list}
        significant: Dict[str, Any] = {name: None for name in runtime_list}
        p_values_mw: Dict[str, Any] = {name: None for name in runtime_list}
        significant_mw: Dict[str, Any] = {
            name: None for name in runtime_list
        }
        p_values_adj: Dict[str, Any] = {name: None for name in runtime_list}
        significant_adj: Dict[str, Any] = {
            name: None for name in runtime_list
        }
        p_values_mw_adj: Dict[str, Any] = {
            name: None for name in runtime_list
        }
        significant_mw_adj: Dict[str, Any] = {
            name: None for name in runtime_list
        }
        if compute_significance:
            eager_runs = raw_runs.get("eager")
            for name in runtime_list:
                if name == "eager":
                    p_values[name] = 1.0
                    significant[name] = False
                    p_values_mw[name] = 1.0
                    significant_mw[name] = False
                    continue
                runs = raw_runs.get(name)
                if (
                    isinstance(eager_runs, list)
                    and isinstance(runs, list)
                    and len(eager_runs) >= 2
                    and len(runs) >= 2
                ):
                    try:
                        test = welch_t_test(eager_runs, runs, alpha=alpha)
                    except ValueError:
                        pass
                    else:
                        p_values[name] = float(test["p_value"])
                        significant[name] = bool(test["significant"])
                    try:
                        mw_test = mann_whitney_u_test(
                            eager_runs, runs, alpha=alpha
                        )
                    except ValueError:
                        pass
                    else:
                        p_values_mw[name] = float(mw_test["p_value"])
                        significant_mw[name] = bool(mw_test["significant"])
            p_values_adj["eager"] = 1.0
            significant_adj["eager"] = False
            p_values_mw_adj["eager"] = 1.0
            significant_mw_adj["eager"] = False
            compared = [
                name
                for name in runtime_list
                if name != "eager" and p_values[name] is not None
            ]
            adjusted = holm_bonferroni(
                [p_values[name] for name in compared]
            )
            for name, p_adj in zip(compared, adjusted):
                p_values_adj[name] = float(p_adj)
                significant_adj[name] = bool(p_adj < alpha)
            compared_mw = [
                name
                for name in runtime_list
                if name != "eager" and p_values_mw[name] is not None
            ]
            adjusted_mw = holm_bonferroni(
                [p_values_mw[name] for name in compared_mw]
            )
            for name, p_adj in zip(compared_mw, adjusted_mw):
                p_values_mw_adj[name] = float(p_adj)
                significant_mw_adj[name] = bool(p_adj < alpha)
        result["p_value"] = p_values
        result["significant"] = significant
        result["p_value_adj"] = p_values_adj
        result["significant_adj"] = significant_adj
        result["p_value_mann_whitney"] = p_values_mw
        result["significant_mann_whitney"] = significant_mw
        result["p_value_mann_whitney_adj"] = p_values_mw_adj
        result["significant_mann_whitney_adj"] = significant_mw_adj

        def _build_environment() -> Dict[str, Any]:
            return get_environment_info(
                device=device_str,
                use_amp=any(
                    name in runtime_list for name in ("amp", "fp16", "bf16")
                ),
                amp_dtype=amp_dtype,
                frequency=None if adaptive else frequency,
                skip_first=None if adaptive else skip_first,
                skip_last=None if adaptive else skip_last,
            )

        environment: Optional[Dict[str, Any]] = None
        if include_environment:
            environment = _build_environment()
            result["environment"] = environment
        if adaptive and adaptive_meta is not None:
            result["adaptive"] = adaptive_meta

        if fancy_print:
            printable: Dict[str, str] = {}
            for name in runtime_list:
                lat = result[latency_metric].get(name)
                lat_text = (
                    f"{_format_value(lat, precision)} ms"
                    if isinstance(lat, (int, float))
                    and not isinstance(lat, bool)
                    else str(lat)
                )
                drift_max = result.get("max_abs_err", {}).get(name)
                drift_cos = result.get("cosine_sim", {}).get(name)
                printable[name] = (
                    f"lat={lat_text} "
                    f"speedup={_format_value(speedup.get(name), precision)} "
                    f"overhead={_format_value(compile_overhead.get(name), precision)} "
                    f"max_abs={_format_value(drift_max, precision)} "
                    f"cos={_format_value(drift_cos, precision)}"
                )
            fancy_printer(printable, title="runtime comparison")

        if export_format is not None:
            metadata = environment
            if metadata is None and (
                export_fmt == "json"
                or (export_fmt == "latex" and include_latex_comments)
            ):
                metadata = _build_environment()
            export_result = {
                key: value
                for key, value in result.items()
                if key not in ("environment", "adaptive")
            }
            export_headers: Dict[str, str] = {}
            for key in export_result:
                if key == latency_metric:
                    export_headers[key] = key + " (ms)"
                elif key.startswith(latency_metric + "_"):
                    suffix = key[len(latency_metric):]
                    if suffix == "_tail_ratio":
                        export_headers[key] = key + " (p99/p50)"
                    elif suffix in (
                        "_std",
                        "_p50",
                        "_p95",
                        "_p99",
                        "_ci95_low",
                        "_ci95_high",
                    ):
                        export_headers[key] = key + " (ms)"
                elif key == "size":
                    export_headers[key] = "size (B)"
                elif key == "compile_overhead_ms":
                    export_headers[key] = "compile_overhead_ms (ms)"
                elif key == "breakeven_runs":
                    export_headers[key] = "breakeven_runs (runs)"
                elif key == "speedup":
                    export_headers[key] = "speedup (x)"
                elif key == "p_value":
                    export_headers[key] = "p_value (vs eager)"
                elif key == "significant":
                    export_headers[key] = "significant (vs eager)"
                elif key == "p_value_adj":
                    export_headers[key] = "p_value_adj (vs eager)"
                elif key == "significant_adj":
                    export_headers[key] = "significant_adj (vs eager)"
                elif key == "p_value_mann_whitney":
                    export_headers[key] = "p_value_mann_whitney (vs eager)"
                elif key == "significant_mann_whitney":
                    export_headers[key] = "significant_mann_whitney (vs eager)"
                elif key == "p_value_mann_whitney_adj":
                    export_headers[key] = "p_value_mann_whitney_adj (vs eager)"
                elif key == "significant_mann_whitney_adj":
                    export_headers[key] = "significant_mann_whitney_adj (vs eager)"
                elif key in (
                    "throughput", "throughput_cpu", "throughput_gpu"
                ) or key.startswith("throughput_gpu["):
                    export_headers[key] = key + " (samples/s)"
            exported = export_table(
                export_result,
                runtime_list,
                export_format,
                export_path,
                headers=export_headers or None,
                metadata=metadata,
                booktabs=booktabs,
            )
            if export_path is None and fancy_print:
                print()
                print(exported, end="")

        return result
    finally:
        for variant in variants.values():
            if isinstance(variant, ONNXRuntimeWrapper):
                variant.close()
        variants.clear()
        if owned_tmpdir is not None:
            owned_tmpdir.cleanup()
