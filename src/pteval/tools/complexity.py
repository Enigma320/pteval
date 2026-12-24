"""Model complexity metrics: parameters, size, MACs, and FLOPs.

Computes per-model parameter counts, storage size in bytes, multiply-accumulate
operations, and floating-point operations for one forward pass. Uses
``calflops``, ``thop``, or PyTorch's native FLOP counter, and restores each
model's training mode and buffers after profiling.

Key entry points: :func:`get_count_par`, :func:`get_count_par_details`,
:func:`get_size`, :func:`get_macs`, and :func:`get_flops`.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Union

import torch
import torch.nn as nn

from ..utils import (
    calflops_exist,
    fancy_printer,
    get_model_device,
    input_handler,
    model_handler,
    parse_parameter_details,
    push_to_device,
    thop_exist,
)
from ..utils.device import _torch_flop_counter_available
from .config import auto_update_defaults, tools_cfg

_UNINITIALIZED_TENSOR_TYPES = tuple(
    t
    for t in (
        getattr(torch.nn.parameter, "UninitializedParameter", None),
        getattr(torch.nn.parameter, "UninitializedBuffer", None),
    )
    if isinstance(t, type)
)


def _is_uninitialized(value: Any) -> bool:
    return bool(_UNINITIALIZED_TENSOR_TYPES) and isinstance(value, _UNINITIALIZED_TENSOR_TYPES)


def _load_calflops_pipeline() -> Any:
    """Import ``CalFlopsPipline`` with a fallback for the module name."""
    import_error = None
    for module_name in ("calflops.calculate_pipline", "calflops.calculate_pipeline"):
        try:
            module = __import__(module_name, fromlist=["CalFlopsPipline"])
            return module.CalFlopsPipline
        except (ImportError, AttributeError) as exc:
            if import_error is None:
                import_error = exc
    raise ImportError(
        "Could not import CalFlopsPipline from calflops. "
        "Checked 'calflops.calculate_pipline' and 'calflops.calculate_pipeline'. "
        "Install a compatible version via: pip install --upgrade calflops"
    ) from import_error


@auto_update_defaults
def get_count_par(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    trainable_only: bool = True,
    fancy_print: bool = tools_cfg.fancy_print,
    **kwargs: Any,
) -> Dict[str, int]:
    r"""Count parameters for one or more models.

    Parameters are counted per model, not added across models. By default only
    parameters with ``requires_grad=True`` are counted.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        trainable_only (bool, optional): If ``True``, count only parameters with
            ``requires_grad=True``. If ``False``, include frozen parameters.
            Defaults to ``True``.
        fancy_print (bool, optional): If ``True``, print a formatted table.
            Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, int]: Model name to parameter count. A single unnamed model uses
        the key ``"model_1"``.

    Raises:
        TypeError: If ``models`` has an unsupported type.

    Examples:
        >>> model = nn.Linear(10, 5)
        >>> get_count_par(model, fancy_print=False)
        {'model_1': 55}
        >>> models = {
        ...     'encoder': nn.Linear(10, 20),
        ...     'decoder': nn.Linear(20, 5),
        ... }
        >>> get_count_par(models, fancy_print=False)
        {'encoder': 220, 'decoder': 105}

    See Also:
        :func:`get_flops`, :func:`get_macs`, :func:`get_size`
    """
    if kwargs['handle_args']:
        models = model_handler(models)

    out = {}
    for id, model in models.items():

        out[id] = sum(
            p.numel()
            for p in model.parameters()
            if not _is_uninitialized(p) and (p.requires_grad or not trainable_only)
        )

    if fancy_print:
        fancy_printer(out, title="num params")

    return out

@auto_update_defaults
def get_count_par_details(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    max_depth: int = 4,
    trainable_only: bool = True,
    auto_unit: bool = tools_cfg.auto_unit,
    precision: int = tools_cfg.precision,
    fancy_print: bool = tools_cfg.fancy_print,
    **kwargs: Any,
) -> Dict[str, Dict[str, str]]:

    r"""Return per-layer parameter details for one or more models.

    The function walks the model hierarchy up to ``max_depth`` levels. Each value
    is a string with indentation and tensor shapes, for example
    ``"  layer.weight 55 (5, 11)"``. Even when ``auto_unit=False``, the values are
    formatted strings, not raw integers.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        max_depth (int, optional): Maximum hierarchy depth to traverse.
            Defaults to ``4``.
        trainable_only (bool, optional): If ``True``, count only parameters with
            ``requires_grad=True``. Defaults to ``True``.
        auto_unit (bool, optional): If ``True``, add unit suffixes such as K, M,
            B, and T. If ``False``, values still include indentation and tensor
            shapes. Defaults to ``tools_cfg.auto_unit``.
        precision (int, optional): Decimal places when ``auto_unit=True``.
            Defaults to ``tools_cfg.precision``.
        fancy_print (bool, optional): If ``True``, print formatted tables.
            Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, Dict[str, str]]: Model name to a dictionary of indented layer
        names and formatted count strings. The dictionary starts with ``"Total"``.

    Raises:
        TypeError: If ``models`` has an unsupported type.

    Examples:
        >>> model = nn.Sequential(nn.Conv2d(8, 16, 3, 1), nn.BatchNorm2d(16), nn.ReLU())
        >>> details = get_count_par_details(model, auto_unit=True, fancy_print=False)
        >>> details['model_1']['Total']
        '1.2K'
    """
    if kwargs['handle_args']:
        models = model_handler(models)
    out = {}
    for id, model in models.items():

        r = parse_parameter_details(
            model,
            max_depth,
            auto_unit,
            report_shapes=True,
            precision=precision,
            trainable_only=trainable_only,
        )


        out[id] = r

        if fancy_print:
            fancy_printer(r, f"#Parameters of {id}")
            print("\n")

    return out

@auto_update_defaults
def get_size(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    fancy_print: bool = tools_cfg.fancy_print,
    include_buffers: bool = True,
    **kwargs: Any,
) -> Dict[str, int]:

    r"""Return storage size in bytes for one or more models.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        fancy_print (bool, optional): If ``True``, print a formatted table.
            Defaults to ``tools_cfg.fancy_print``.
        include_buffers (bool, optional): If ``True``, include model buffers (full
            ``state_dict`` storage). If ``False``, count parameters only.
            Defaults to ``True``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, int]: Model name to size in bytes (raw byte counts). Display
        helpers such as :func:`pteval.evaluate_models` scale bytes with IEC
        binary units (powers of 1024: KiB, MiB, GiB, TiB). If a model defines
        ``_pteval_size_bytes``, that integer byte value is reported instead.

    Raises:
        TypeError: If ``models`` has an unsupported type.

    Examples:
        >>> get_size(nn.Linear(5, 20), fancy_print=False)
        {'model_1': 480}
        >>> get_size(nn.BatchNorm1d(4), fancy_print=False, include_buffers=False)
        {'model_1': 32}
    """

    if kwargs['handle_args']:
        models = model_handler(models)
    out = {}
    for id, model in models.items():
        override_size = getattr(model, "_pteval_size_bytes", None)
        if override_size is not None:
            out[id] = int(override_size)
            continue
        param_size = 0
        for param in model.parameters():
            if _is_uninitialized(param):
                continue
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        if include_buffers:
            for buffer in model.buffers():
                if _is_uninitialized(buffer):
                    continue
                buffer_size += buffer.nelement() * buffer.element_size()
        out[id] = (param_size + buffer_size)

    if fancy_print:
        fancy_printer(out, title="Model size")
    return out

@auto_update_defaults
def get_macs(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, Any], List[torch.Tensor], torch.Tensor],
    fancy_print: bool = tools_cfg.fancy_print,
    **kwargs: Any,
) -> Dict[str, Union[int, str]]:
    r"""Calculate the total Multiply-Accumulate operations (MACs) for the provided model(s).

    Computes per-model MACs for a single forward pass using the corresponding input(s).
    Uses ``calflops`` when installed, falling back to ``thop`` otherwise. Each model is
    temporarily switched to evaluation mode under ``torch.no_grad()``, and its original
    training mode and buffers are restored after profiling.

    .. note::
        When ``thop`` is used, temporary ``total_ops`` and ``total_params`` buffers
        injected by ``thop.profile`` are automatically removed after measurement so
        subsequent calls to :func:`get_size` or ``state_dict()`` remain unaffected.

    See Also:
        :func:`get_flops`: Floating-Point Operations (FLOPs) calculation.
        :func:`get_count_par`: Parameter counting.
        :func:`get_size`: Model storage size.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            PyTorch model(s) to analyze: a single ``nn.Module``, a list of
            ``nn.Module`` instances, or a dictionary mapping model names to
            ``nn.Module`` instances.
        inputs (Union[Dict[str, Any], List[torch.Tensor], torch.Tensor]):
            Input(s) corresponding to ``models``. Supports single tensors,
            tuples or lists, Hugging Face input mappings, or a dictionary keyed
            by model names.
        fancy_print (bool, optional): If ``True``, print the output as a
            formatted table. Defaults to ``tools_cfg.fancy_print``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``
            (for example ``handle_args`` and ``auto_unpacking``).

    Returns:
        Dict[str, Union[int, str]]: Mapping from model names to their total MACs count.
        If profiling fails for an individual model, a ``RuntimeWarning`` is issued and
        its value is set to ``"ERROR"``. If only the ``calflops`` cleanup fails after
        a successful measurement, the measured value is kept and a
        ``RuntimeWarning`` is issued. This matches :func:`get_flops`.

    Raises:
        ImportError: If neither ``calflops`` nor ``thop`` is installed.
        TypeError: If ``models`` or ``inputs`` has an unsupported type.

    Examples:
        >>> import torch
        >>> import torch.nn as nn
        >>> model = nn.Sequential(
        ...     nn.Conv2d(8, 16, 3, 1),
        ...     nn.BatchNorm2d(16),
        ...     nn.ReLU(),
        ... )
        >>> x = torch.randn(1, 8, 48, 48)
        >>> get_macs(model, x, fancy_print=False)  # doctest: +SKIP
        {'model_1': 2539200}

    References:
        * ``calflops``: https://github.com/MrYxJ/calculate-flops.pytorch
        * ``thop``: https://github.com/Lyken17/pytorch-OpCounter
    """
    use_calflops = calflops_exist()
    use_thop = False if use_calflops else thop_exist()

    if not use_calflops and not use_thop:
        raise ImportError(
            "Calculating MACs requires either 'calflops' or 'thop'. "
            "Install one via: pip install calflops  (or: pip install thop)"
        )

    if kwargs.get("handle_args", tools_cfg.handle_args):
        models = model_handler(models)
        inputs = input_handler(
            models, inputs, kwargs.get("auto_unpacking", tools_cfg.auto_unpacking)
        )

    if use_calflops:
        CalFlopsPipline = _load_calflops_pipeline()

        def _estimate_macs(model: nn.Module, inp: Any, model_id: str) -> int:
            prev_training = model.training
            model_dev = get_model_device(model)
            inp_dev = None
            cfp = None
            started = False
            succeeded = False
            result = 0
            try:
                inp_dev = push_to_device(inp, model_dev) if model_dev is not None else inp
                model.eval()
                cfp = CalFlopsPipline(
                    model, include_backPropagation=False, compute_bp_factor=2
                )
                cfp.start_flops_calculate(ignore_list=None)
                started = True
                with torch.no_grad():
                    _ = model(inp_dev)
                result = int(cfp.get_total_macs(as_string=False))
                succeeded = True
            finally:
                end_error = None
                if cfp is not None:
                    try:
                        cfp.end_flops_calculate()
                    except Exception as exc:
                        end_error = exc
                model.train(prev_training)
                inp_dev = None
                cfp = None
                if model_dev is not None and model_dev.type == "cuda":
                    torch.cuda.empty_cache()
                if end_error is not None and started and succeeded:
                    warnings.warn(
                        f"calflops measured MACs for model '{model_id}', but "
                        f"cleanup failed: {end_error}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            return result
    else:
        from thop import profile

        def _estimate_macs(model: nn.Module, inp: Any, model_id: str) -> int:
            prev_training = model.training
            model_dev = get_model_device(model)
            inp_dev = push_to_device(inp, model_dev) if model_dev is not None else inp
            existing_buffers = {
                (id(m), attr)
                for m in model.modules()
                for attr in ("total_ops", "total_params")
                if attr in m._buffers
            }
            existing_hooks = {
                id(m): dict(m._forward_hooks) for m in model.modules()
            }
            model.eval()
            try:
                with torch.no_grad():
                    macs, _ = profile(model, inputs=(inp_dev,), verbose=False)
                return int(macs)
            finally:
                for m in model.modules():
                    for attr in ("total_ops", "total_params"):
                        if (id(m), attr) not in existing_buffers and attr in m._buffers:
                            del m._buffers[attr]
                    saved_hooks = existing_hooks.get(id(m))
                    if saved_hooks is not None:
                        for hook_id in list(m._forward_hooks.keys()):
                            if hook_id not in saved_hooks:
                                del m._forward_hooks[hook_id]
                        for hook_id, hook in saved_hooks.items():
                            if hook_id not in m._forward_hooks:
                                m._forward_hooks[hook_id] = hook
                model.train(prev_training)
                del inp_dev
                if model_dev is not None and model_dev.type == "cuda":
                    torch.cuda.empty_cache()

    out: Dict[str, Union[int, str]] = {}
    for model_id, model in models.items():
        macs: Union[int, str] = "ERROR"
        try:
            macs = _estimate_macs(model, inputs[model_id], model_id)
        except Exception as e:
            warnings.warn(
                f"Cannot estimate MACs for model '{model_id}': {e}",
                RuntimeWarning,
                stacklevel=2,
            )
        out[model_id] = macs

    if fancy_print:
        fancy_printer(out, title="MACs")

    return out


@auto_update_defaults
def get_flops(
    models: Union[Dict[str, nn.Module], List[nn.Module], nn.Module],
    inputs: Union[Dict[str, Any], List[torch.Tensor], torch.Tensor],
    fancy_print: bool = tools_cfg.fancy_print,
    backend: str = "auto",
    **kwargs: Any,
) -> Dict[str, Union[int, str]]:
    r"""Calculate the total Floating-Point Operations (FLOPs) for the provided model(s).

    Computes per-model FLOPs for a single forward pass. The default backend is
    ``calflops``. With ``backend="torch"``, or with ``backend="auto"`` when
    ``calflops`` is absent on PyTorch >= 2.1, PyTorch's native
    ``torch.utils.flop_counter.FlopCounterMode`` is used. Each model is
    temporarily switched to evaluation mode under ``torch.no_grad()``, and its
    original training mode is restored after profiling.

    See Also:
        :func:`get_macs`: Multiply-Accumulate Operations (MACs) calculation.
        :func:`get_count_par`: Parameter counting.
        :func:`get_size`: Model storage size.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            PyTorch model(s) to analyze: a single ``nn.Module``, a list of
            ``nn.Module`` instances, or a dictionary mapping model names to
            ``nn.Module`` instances.
        inputs (Union[Dict[str, Any], List[torch.Tensor], torch.Tensor]):
            Input(s) corresponding to ``models``. Supports single tensors,
            tuples or lists, Hugging Face input mappings, or a dictionary keyed
            by model names.
        fancy_print (bool, optional): If ``True``, print the output as a
            formatted table. Defaults to ``tools_cfg.fancy_print``.
        backend (str, optional): ``"auto"``, ``"calflops"``, or ``"torch"``.
            ``"auto"`` uses calflops when installed, otherwise the native
            PyTorch FlopCounterMode on PyTorch >= 2.1. Defaults to ``"auto"``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``
            (for example ``handle_args`` and ``auto_unpacking``).

    Returns:
        Dict[str, Union[int, str]]: Mapping from model names to their total FLOPs count.
        If profiling fails for an individual model, a ``RuntimeWarning`` is issued and
        its value is set to ``"ERROR"``. If only the ``calflops`` cleanup fails after
        a successful measurement, the measured value is kept and a
        ``RuntimeWarning`` is issued. This matches :func:`get_macs`.

    Raises:
        ImportError: If the selected backend is unavailable.
        ValueError: If ``backend`` is not supported.
        TypeError: If ``models`` or ``inputs`` has an unsupported type.

    Examples:
        >>> import torch
        >>> import torch.nn as nn
        >>> model = nn.Sequential(
        ...     nn.Conv2d(8, 16, 3, 1),
        ...     nn.BatchNorm2d(16),
        ...     nn.ReLU(),
        ... )
        >>> x = torch.randn(1, 8, 48, 48)
        >>> get_flops(model, x, fancy_print=False)  # doctest: +SKIP
        {'model_1': 5112256}

    References:
        * ``calflops``: https://github.com/MrYxJ/calculate-flops.pytorch
    """
    backend = str(backend).lower()
    if backend not in ("auto", "calflops", "torch"):
        raise ValueError(
            f"backend must be 'auto', 'calflops', or 'torch', got {backend!r}."
        )
    calflops_ready = calflops_exist()
    torch_ready = _torch_flop_counter_available()
    if backend == "calflops" and not calflops_ready:
        raise ImportError(
            "Calculating FLOPs requires the 'calflops' library. "
            "Install it via: pip install calflops"
        )
    if backend == "torch" and not torch_ready:
        raise ImportError(
            "The native FLOPs backend needs PyTorch >= 2.1 with "
            "torch.utils.flop_counter.FlopCounterMode. Install calflops or "
            "upgrade PyTorch."
        )
    use_torch_backend = backend == "torch" or (
        backend == "auto" and not calflops_ready and torch_ready
    )
    if not use_torch_backend and not calflops_ready:
        raise ImportError(
            "Calculating FLOPs requires the 'calflops' library on this PyTorch "
            "version. Install it via: pip install calflops, or use PyTorch >= 2.1 "
            "with backend='torch'."
        )

    if kwargs.get("handle_args", tools_cfg.handle_args):
        models = model_handler(models)
        inputs = input_handler(
            models, inputs, kwargs.get("auto_unpacking", tools_cfg.auto_unpacking)
        )

    CalFlopsPipline = None if use_torch_backend else _load_calflops_pipeline()

    out: Dict[str, Union[int, str]] = {}
    for model_id, model in models.items():
        flops: Union[int, str] = "ERROR"
        prev_training = model.training
        model_dev = get_model_device(model)
        inp_dev = None
        cfp = None
        started = False
        succeeded = False
        try:
            inp_dev = (
                push_to_device(inputs[model_id], model_dev)
                if model_dev is not None
                else inputs[model_id]
            )
            model.eval()
            if use_torch_backend:
                from torch.utils.flop_counter import FlopCounterMode

                with FlopCounterMode(display=False) as counter:
                    with torch.no_grad():
                        _ = model(inp_dev)
                flops = int(counter.get_total_flops())
                succeeded = True
            else:
                cfp = CalFlopsPipline(
                    model, include_backPropagation=False, compute_bp_factor=2
                )
                cfp.start_flops_calculate(ignore_list=None)
                started = True
                with torch.no_grad():
                    _ = model(inp_dev)
                flops = int(cfp.get_total_flops(as_string=False))
                succeeded = True
        except Exception as e:
            warnings.warn(
                f"Cannot estimate FLOPs for model '{model_id}': {e}",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            end_error = None
            if cfp is not None:
                try:
                    cfp.end_flops_calculate()
                except Exception as exc:
                    end_error = exc
            inp_dev = None
            cfp = None
            model.train(prev_training)
            if model_dev is not None and model_dev.type == "cuda":
                torch.cuda.empty_cache()
            if end_error is not None and started and succeeded:
                warnings.warn(
                    f"calflops measured FLOPs for model '{model_id}', but "
                    f"cleanup failed: {end_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        out[model_id] = flops

    if fancy_print:
        fancy_printer(out, title="FLOPs")

    return out
