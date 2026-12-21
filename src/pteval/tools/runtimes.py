from __future__ import annotations

import copy
import math
import os
import shutil
import tempfile
import weakref
from collections.abc import Mapping
from importlib.util import find_spec
from typing import Any, Dict, Iterable, Optional, Union

import torch
import torch.nn as nn

from ..utils import (
    export_table,
    fancy_printer,
    get_model_device,
    input_handler,
    model_handler,
    push_to_device,
    welch_t_test,
)
from ..utils.device import _make_amp_ctx
from ..utils.formatting import normalize_export_format
from .config import auto_update_defaults, tools_cfg
from .environment import get_environment_info
from .scaling import _validate_device
from .timing import ExecutionTimer, get_inference_time

__all__ = [
    "ONNXRuntimeWrapper",
    "build_runtime_variants",
    "compare_runtimes",
    "get_output_drift",
]

_SUPPORTED_RUNTIMES = (
    "eager",
    "compile",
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
    dynamic output shape, the output falls back to a CPU binding.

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
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.onnx_path, providers=providers)
        self._output_infos = list(self.session.get_outputs())
        self._input_names = [item.name for item in self.session.get_inputs()]
        self._output_names = [item.name for item in self._output_infos]

    def to(self, *args: Any, **kwargs: Any) -> ONNXRuntimeWrapper:
        """Keep the ONNX Runtime session bound to its provider."""
        return self

    def close(self) -> None:
        """Delete the managed temporary directory for an exported model."""
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None
        self._tmpdir = None

    def __enter__(self) -> ONNXRuntimeWrapper:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    def _forward_io_binding(
        self, tensors: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        import numpy as np

        device_id = self._device.index if self._device.index is not None else 0
        io_binding = self.session.io_binding()
        bound_inputs = []
        for name, tensor in tensors.items():
            tensor = tensor.to(self._device).contiguous()
            bound_inputs.append(tensor)
            io_binding.bind_input(
                name=name,
                device_type="cuda",
                device_id=device_id,
                element_type=_torch_to_numpy_dtype(np, tensor.dtype),
                shape=tuple(int(dim) for dim in tensor.shape),
                buffer_ptr=tensor.data_ptr(),
            )
        out_info = self._output_infos[0]
        out_shape = list(out_info.shape)
        static_shape = bool(out_shape) and all(
            isinstance(dim, int) and dim > 0 for dim in out_shape
        )
        if static_shape:
            out_tensor = torch.empty(
                tuple(int(dim) for dim in out_shape),
                dtype=_onnx_type_to_torch_dtype(out_info.type),
                device=self._device,
            )
            io_binding.bind_output(
                name=self._output_names[0],
                device_type="cuda",
                device_id=device_id,
                element_type=_onnx_type_to_numpy_dtype(np, out_info.type),
                shape=tuple(int(dim) for dim in out_shape),
                buffer_ptr=out_tensor.data_ptr(),
            )
            self.session.run_with_iobinding(io_binding)
            return out_tensor
        io_binding.bind_output(name=self._output_names[0])
        self.session.run_with_iobinding(io_binding)
        outputs = io_binding.copy_outputs_to_cpu()
        return torch.from_numpy(np.asarray(outputs[0])).to(self._device)

    def forward(self, x: Any = None, **kwargs: Any) -> torch.Tensor:
        r"""Run the ONNX Runtime session on ``x``.

        Args:
            x (Any): Tensor, mapping, or tuple/list of input tensors. Mapping
                keys that match ONNX input names are matched by name; other
                structures are matched by order. When ``x`` is ``None``,
                keyword arguments are used as a mapping input.

        Returns:
            torch.Tensor: The first ONNX output as a PyTorch tensor.

        Raises:
            TypeError: If the input type is not supported or both positional
                and keyword inputs are given.
            ValueError: If the number of input tensors does not match the
                ONNX model.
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
) -> Dict[str, nn.Module]:
    r"""Build runtime variants of one model without mutating the caller model.

    Each variant is a deep copy of the input model, so the original model keeps
    its weights, mode, and device. Supported runtime names are:

    - ``'eager'``: FP32 baseline copy.
    - ``'compile'``: ``torch.compile`` copy. Needs PyTorch >= 2.0.
    - ``'amp'``: copy that runs inside ``torch.autocast`` with ``amp_dtype``.
    - ``'fp16'``: autocast with ``torch.float16`` (CUDA and MPS).
    - ``'bf16'``: autocast with ``torch.bfloat16``.
    - ``'int8'``: dynamic INT8 quantization (CPU only). Models with more
      ``Conv2d`` parameters than ``Linear`` parameters use ONNX Runtime
      quantization when ``onnx`` and ``onnxruntime`` are installed; other
      models use PyTorch ``quantize_dynamic``.
    - ``'onnx'``: FP32 ONNX export in :class:`ONNXRuntimeWrapper`.
    - ``'onnx_int8'``: dynamic INT8 ONNX export in
      :class:`ONNXRuntimeWrapper`.

    ONNX exports are written to ``onnx_dir`` when given. If ``onnx_dir`` is
    ``None``, a temporary directory is created and kept alive by the returned
    wrapper objects.

    Args:
        model (nn.Module): Model to copy and convert.
        inputs (Any, optional): Sample input for ONNX export. Required when
            ``runtimes`` contains ``'onnx'`` or ``'onnx_int8'``. Supports a
            tensor, a mapping of tensors, or a list or tuple of tensors.
            Defaults to ``None``.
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

    Returns:
        Dict[str, nn.Module]: Runtime name to model variant.

    Raises:
        ValueError: If ``runtimes`` is empty, has duplicates or unknown names,
            if ONNX export has no ``inputs``, if ``'int8'`` is used on a
            non-CPU device, or if the model and inputs do not match.
        ImportError: If ``onnx`` or ``onnxruntime`` is needed but not
            installed.
        RuntimeError: If ``torch.compile`` or a requested backend is not
            available, or if export or quantization fails.

    Example:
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

    owned_tmpdir: Optional[str] = None
    work_dir = os.fspath(onnx_dir) if onnx_dir is not None else None
    if needs_onnx and work_dir is None:
        owned_tmpdir = tempfile.mkdtemp(prefix="pteval_onnx_")
        work_dir = owned_tmpdir
    if work_dir is not None and needs_onnx:
        os.makedirs(work_dir, exist_ok=True)

    variants: Dict[str, nn.Module] = {}
    onnx_fp32_path: Optional[str] = None
    onnx_int8_path: Optional[str] = None

    def _ensure_onnx_fp32() -> str:
        nonlocal onnx_fp32_path
        if onnx_fp32_path is None:
            onnx_fp32_path = os.path.join(work_dir, "model.onnx")
            _export_onnx(
                baseline, base_input, onnx_fp32_path, onnx_opset_version
            )
        return onnx_fp32_path

    def _ensure_onnx_int8() -> str:
        nonlocal onnx_int8_path
        if onnx_int8_path is None:
            onnx_int8_path = os.path.join(work_dir, "model_int8.onnx")
            _quantize_onnx_model(_ensure_onnx_fp32(), onnx_int8_path)
        return onnx_int8_path

    def _register_cleanup(wrapper: ONNXRuntimeWrapper) -> ONNXRuntimeWrapper:
        if owned_tmpdir is not None:
            wrapper._finalizer = weakref.finalize(
                wrapper, _cleanup_dir, owned_tmpdir
            )
        return wrapper

    for runtime in runtime_list:
        if runtime == "eager":
            variants[runtime] = copy.deepcopy(baseline)
        elif runtime == "compile":
            compile_fn = _require_torch_compile()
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
            else:
                variants[runtime] = _quantize_torch_dynamic(baseline)
        else:
            if runtime == "onnx":
                wrapper = ONNXRuntimeWrapper(
                    _ensure_onnx_fp32(), device=str(torch_dev)
                )
            else:
                wrapper = ONNXRuntimeWrapper(
                    _ensure_onnx_int8(), device=str(torch_dev)
                )
            variants[runtime] = _register_cleanup(wrapper)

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
    if ref_flat.numel() == 0:
        max_abs = 0.0
        mean_abs = 0.0
        cosine = 1.0
    else:
        diff = (ref_flat - cand_flat).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        ref_norm = torch.norm(ref_flat).item()
        cand_norm = torch.norm(cand_flat).item()
        if ref_norm == 0.0 and cand_norm == 0.0:
            cosine = 1.0
        elif ref_norm == 0.0 or cand_norm == 0.0:
            cosine = 0.0
        else:
            cosine = torch.dot(ref_flat, cand_flat).item() / (
                ref_norm * cand_norm
            )
            cosine = max(-1.0, min(1.0, cosine))
    result = {
        "max_abs_err": float(max_abs),
        "mean_abs_err": float(mean_abs),
        "cosine_sim": float(cosine),
    }
    if ref.ndim >= 2 and ref_flat.numel() > 0:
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
        device (Union[str, torch.device], optional): Device for the forward
            passes. Defaults to ``'cpu'``.

    Returns:
        Dict[str, Dict[str, float]]: Candidate name to ``max_abs_err``,
        ``mean_abs_err``, ``cosine_sim``, and, for outputs with two or more
        dimensions, ``top1_match`` (fraction of matching ``argmax`` labels).

    Raises:
        TypeError: If an output has no extractable tensor.
        ValueError: If a candidate output shape differs from the reference.
        RuntimeError: If the selected device is not available.

    Example:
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

    if (
        isinstance(inputs, Mapping)
        and inputs
        and all(key in cand_map for key in inputs)
    ):
        shared_input = False
        first_name = next(iter(cand_map))
        reference_input = inputs.get("eager", inputs[first_name])
    else:
        shared_input = True
        reference_input = inputs

    records = []
    for model_obj in [reference, *cand_map.values()]:
        records.append(
            (model_obj, model_obj.training, get_model_device(model_obj))
        )
    try:
        for model_obj, _, _ in records:
            model_obj.to(torch_dev)
            model_obj.eval()
        ref_inp = push_to_device(reference_input, torch_dev)
        with torch.no_grad():
            ref_tensor = _extract_primary_tensor(reference(ref_inp)).detach().cpu()
        del ref_inp
        drift: Dict[str, Dict[str, float]] = {}
        for name, candidate in cand_map.items():
            cand_inp = push_to_device(
                inputs if shared_input else inputs[name], torch_dev
            )
            with torch.no_grad():
                cand_tensor = (
                    _extract_primary_tensor(candidate(cand_inp)).detach().cpu()
                )
            del cand_inp
            drift[name] = _compute_drift(ref_tensor, cand_tensor)
        return drift
    finally:
        for model_obj, prev_training, orig_device in records:
            if orig_device is not None:
                try:
                    model_obj.to(orig_device)
                except RuntimeError:
                    model_obj.cpu()
            model_obj.train(prev_training)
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
    **kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    r"""Benchmark and compare PyTorch runtime variants of one model.

    This function builds runtime variants with :func:`build_runtime_variants`
    and times them with :func:`evaluate_models`. All variants share the same
    inputs, warmup, cooldown, and outlier settings. For the ``'compile'``
    variant, the first forward pass is timed before the steady-state loop to
    estimate ``compile_overhead_ms = max(0, cold_run_ms - steady_mean_ms)``.
    Output drift against the ``'eager'`` FP32 variant is measured with
    :func:`get_output_drift`. ``speedup`` is ``eager / variant`` for the p50
    latency when ``include_percentiles=True``, or for the mean latency
    otherwise. Speedup above 1.0 means the variant is faster.

    The ``device`` sets the inference target. The ``'int8'`` variant is CPU
    only; ``'onnx_int8'`` works with ONNX Runtime on CPU and CUDA.

    Args:
        model (nn.Module): Model to compare.
        inputs (Any): Input for the model. Supports the same forms as
            :func:`evaluate_models`.
        runtimes (Iterable[str], optional): Runtime names. Must include
            ``'eager'`` as the baseline. Supported names: ``'eager'``,
            ``'compile'``, ``'amp'``, ``'fp16'``, ``'bf16'``, ``'int8'``,
            ``'onnx'``, and ``'onnx_int8'``. Defaults to
            ``('eager', 'compile', 'amp', 'onnx')``.
        device (Union[str, torch.device], optional): Device for inference.
            Defaults to ``'cpu'``.
        frequency (int, optional): Number of timed runs per variant. Defaults
            to ``50``.
        skip_first (int, optional): Initial runs skipped as warmup. Defaults
            to ``10``.
        skip_last (int, optional): Final runs skipped. Defaults to ``2``.
        z_scores_t (float, optional): Z-score threshold for outlier removal
            before latency statistics. The optional Welch t-test uses all
            post-warmup runs without outlier trimming, like
            :func:`compare_models`. Must be ``>= 0``. Defaults to ``2.5``.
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
        compute_significance (bool, optional): If ``True``, also collect raw
            latency runs and run a Welch t-test of each runtime against
            ``'eager'``. Adds ``p_value`` and ``significant`` dictionaries to
            the result. Defaults to ``False``.
        alpha (float, optional): Significance level for the Welch t-tests
            when ``compute_significance=True``. Defaults to ``0.05``.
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
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, Dict[str, Any]]: Metric name to a mapping of runtime name
        to value. Includes latency statistics, ``size``, optional throughput,
        ``compile_overhead_ms``, ``breakeven_runs`` (the minimum number of
        steady-state runs that repays compile overhead, when compiled latency
        is lower than eager latency), ``speedup``, ``max_abs_err``,
        ``mean_abs_err``, ``cosine_sim``, and ``top1_match`` when the output
        has two or more dimensions. ``p_value`` and ``significant`` compare
        each runtime against ``'eager'`` with a Welch t-test (``None`` when
        ``compute_significance=False`` or a runtime failed). When
        ``include_environment=True``, adds the ``environment`` key.

    Raises:
        ValueError: If ``runtimes`` does not include ``'eager'``, if timing or
            variant arguments are invalid, or if inputs are missing.
        ImportError: If a needed ONNX package is not installed.
        RuntimeError: If a device or runtime backend is not available.

    Example:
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
    needs_onnx = any(name in runtime_list for name in ("onnx", "onnx_int8"))
    owned_tmpdir = (
        tempfile.TemporaryDirectory(prefix="pteval_onnx_") if needs_onnx else None
    )
    try:
        work_dir = owned_tmpdir.name if owned_tmpdir is not None else None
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
        )

        compile_overhead: Dict[str, Any] = {
            name: 0.0 for name in runtime_list
        }
        cold_run_ms: Optional[float] = None
        if "compile" in variants:
            compiled = variants["compile"]
            compiled.to(torch_dev)
            compiled.eval()
            sample_input = push_to_device(base_input, torch_dev)
            try:
                elapsed_s, _ = ExecutionTimer.measure_function(
                    compiled,
                    sample_input,
                    cuda_sync=(torch_dev.type == "cuda"),
                    device=torch_dev,
                    no_grad=True,
                )
            finally:
                del sample_input
            cold_run_ms = elapsed_s * 1000.0

        runtime_inputs = {name: base_input for name in runtime_list}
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
        for key, values in raw.items():
            if key == latency_metric:
                continue
            if isinstance(values, Mapping):
                result[key] = dict(values)

        if "compile" in variants:
            steady_mean = result[latency_metric].get("compile")
            if (
                cold_run_ms is not None
                and isinstance(steady_mean, (int, float))
                and not isinstance(steady_mean, bool)
            ):
                compile_overhead["compile"] = max(
                    0.0, cold_run_ms - float(steady_mean)
                )
            else:
                compile_overhead["compile"] = None
        result["compile_overhead_ms"] = compile_overhead

        breakeven_runs: Dict[str, Any] = {
            name: None for name in runtime_list
        }
        if "compile" in variants:
            overhead = compile_overhead.get("compile")
            eager_stat = _stat_for("eager")
            compile_stat = _stat_for("compile")
            if (
                isinstance(overhead, (int, float))
                and not isinstance(overhead, bool)
                and eager_stat is not None
                and compile_stat is not None
                and eager_stat > compile_stat
            ):
                breakeven_runs["compile"] = int(
                    math.ceil(overhead / (eager_stat - compile_stat))
                )
        result["breakeven_runs"] = breakeven_runs

        drift = get_output_drift(
            variants["eager"], variants, base_input, device=torch_dev
        )
        for drift_key in (
            "max_abs_err",
            "mean_abs_err",
            "cosine_sim",
            "top1_match",
        ):
            if any(drift_key in drift[name] for name in drift):
                result[drift_key] = {
                    name: drift.get(name, {}).get(drift_key)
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
        if compute_significance:
            raw_runs = get_inference_time(
                variants,
                runtime_inputs,
                device=device_str,
                fancy_print=False,
                frequency=frequency,
                skip_first=skip_first,
                skip_last=skip_last,
                z_scores_t=float("inf"),
                return_raw_nums=True,
                offload_per_iter=False,
                handle_args=False,
                auto_unpacking=False,
            )
            eager_runs = raw_runs.get("eager")
            for name in runtime_list:
                if name == "eager":
                    p_values[name] = 1.0
                    significant[name] = False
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
                        continue
                    p_values[name] = float(test["p_value"])
                    significant[name] = bool(test["significant"])
        result["p_value"] = p_values
        result["significant"] = significant

        def _build_environment() -> Dict[str, Any]:
            return get_environment_info(
                device=device_str,
                use_amp=any(
                    name in runtime_list for name in ("amp", "fp16", "bf16")
                ),
                amp_dtype=amp_dtype,
                frequency=frequency,
                skip_first=skip_first,
                skip_last=skip_last,
            )

        environment: Optional[Dict[str, Any]] = None
        if include_environment:
            environment = _build_environment()
            result["environment"] = environment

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
                if key != "environment"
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
                        "_p50", "_p95", "_p99", "_ci95_low", "_ci95_high"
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
            )
            if export_path is None and fancy_print:
                print()
                print(exported, end="")

        return result
    finally:
        if owned_tmpdir is not None:
            owned_tmpdir.cleanup()
