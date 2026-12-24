"""Input, model, device, and metric normalization for the tools.

Wraps transformer and multi-input models, rebuilds model containers, and
standardizes the models, inputs, devices, and metrics that a tool call
receives.

Key entry points: :class:`model_wrapper`, :func:`model_handler`,
:func:`input_handler`, and :func:`reconstruct_model`.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

import torch
import torch.nn as nn

from .device import (
    devices,
    get_available_devices,
    get_available_metrics,
    get_model_device,
    metrics,
    push_to_device,
)
from .stats import flatten_iter


class model_wrapper(nn.Module):
    r"""Adapter that makes transformer and multi-input models work with pteval.

    The wrapper can tokenize inputs, pass extra model arguments, call
    ``generate`` instead of ``forward``, and unpack mapping or positional
    inputs. See :meth:`__init__` for all options.

    Examples:
        >>> import torch
        >>> import torch.nn as nn
        >>> from pteval.utils import model_wrapper
        >>> class AddModel(nn.Module):
        ...     def forward(self, x1, x2):
        ...         return x1 + x2
        >>> wrapped = model_wrapper(AddModel(), unpack_positional=True)
        >>> output = wrapped((torch.ones(1), torch.ones(1)))
        >>> output.item()
        2.0
    """
    def __init__(self,
                 model:                nn.Module,
                 unpack_inputs:        bool = True,
                 call_generate_attr:   bool = False,
                 model_args:           Optional[Dict[str, Any]] = None,
                 tokenizer:            Optional[Callable] = None,
                 tokenizer_args:       Optional[Dict[str, Any]] = None,
                 unpack_positional:    bool = False,
                 ) -> None:
        """Create a wrapper for pteval model compatibility.

        Args:
            model (nn.Module): PyTorch model to wrap.
            unpack_inputs (bool, optional): If ``True``, unpack mapping inputs with
                ``**x``. Defaults to ``True``.
            call_generate_attr (bool, optional): If ``True`` and the model has a
                ``generate`` method, call it instead of ``forward``. Defaults to
                ``False``.
            model_args (Optional[Dict[str, Any]]): Extra keyword arguments for the
                model, for example ``{'max_new_tokens': 20}``. If a key also
                exists in the input mapping, ``model_args`` takes precedence.
                Defaults to ``None``.
            tokenizer (Optional[Callable]): Callable or object with ``encode`` that
                preprocesses inputs in ``forward``. Defaults to ``None``.
            tokenizer_args (Optional[Dict[str, Any]]): Keyword arguments for the
                tokenizer. Defaults to ``None``.
            unpack_positional (bool, optional): If ``True``, call the model with
                ``*x`` for tuple or list inputs so multi-input models such as
                ``forward(self, x1, x2)`` work. Takes precedence over
                ``unpack_inputs``. Defaults to ``False``.

        Raises:
            TypeError: In ``forward``, if the input type does not match the
                selected unpack mode.
        """

        super(model_wrapper, self).__init__()
        self.model = model
        self.unpack_inputs = unpack_inputs
        self.unpack_positional = unpack_positional
        self.call_generate_attr = call_generate_attr
        self.tokenizer = tokenizer
        self.model_args = dict(model_args) if model_args is not None else {}
        self.tokenizer_args = dict(tokenizer_args) if tokenizer_args is not None else {}

    @property
    def device(self) -> Optional[torch.device]:
        """Optional[torch.device]: Device of the wrapped model, if any."""
        return get_model_device(self.model)

    def forward(self, x: Any) -> Any:
        r"""Run the wrapped model on ``x``.

        Args:
            x (Any): Mapping input, tuple or list of positional inputs, or raw
                input for the tokenizer.

        Returns:
            Any: Model output.

        Raises:
            TypeError: If the input type does not match the unpack mode, or if
                the tokenizer is not callable and has no ``encode`` method.
        """
        if self.tokenizer is not None:
            if callable(self.tokenizer):
                x = self.tokenizer(x, **self.tokenizer_args)
            elif hasattr(self.tokenizer, "encode"):
                x = self.tokenizer.encode(x, **self.tokenizer_args)
            else:
                raise TypeError(
                    f"tokenizer must be callable or define an 'encode' method, "
                    f"got {type(self.tokenizer).__name__}."
                )
            dev = self.device
            if dev is not None:
                x = push_to_device(x, dev)
        target = self.model
        if self.call_generate_attr:
            if hasattr(self.model, "generate"):
                target = self.model.generate
            else:
                warnings.warn(
                    f"call_generate_attr=True but model '{type(self.model).__name__}' "
                    "has no 'generate' method; using forward instead.",
                    UserWarning,
                    stacklevel=2,
                )
        if self.unpack_positional:
            if not isinstance(x, (tuple, list)):
                raise TypeError(
                    "model_wrapper with unpack_positional=True expects a tuple or list "
                    f"of positional inputs, got {type(x).__name__}."
                )
            return target(*x, **self.model_args)
        if self.unpack_inputs:
            if not isinstance(x, Mapping):
                raise TypeError(
                    "model_wrapper with unpack_inputs=True expects a mapping input, "
                    f"got {type(x).__name__}."
                )
            merged = {**x, **self.model_args}
            return target(**merged)
        return target(x, **self.model_args)
def reconstruct_model(model: nn.Module) -> model_wrapper:
    """Wrap a model so it can accept ``**inputs``.

    Args:
        model (nn.Module): Model to wrap.

    Returns:
        model_wrapper: Wrapped model with keyword-input unpacking enabled.
    """
    return model_wrapper(model)

def convert_to_multi_input(model_names: Iterable[str], inputs: Any) -> Dict[str, Any]:
    r"""Map each model name to the same input payload.

    Args:
        model_names (Iterable[str]): Model names to use as dictionary keys.
        inputs (Any): Input value shared by every model.

    Returns:
        Dict[str, Any]: Dictionary with one entry per model name, and every
        entry points to ``inputs``.
    """
    return {k: inputs for k in model_names}


def _is_unpacking_wrapper(model: Any) -> bool:
    return isinstance(model, model_wrapper) and (
        bool(model.unpack_inputs) or bool(getattr(model, "unpack_positional", False))
    )


def _forward_accepts_multiple_positional(model: Any, n_inputs: int) -> bool:
    if n_inputs <= 1:
        return False
    target = model.model if isinstance(model, model_wrapper) else model
    try:
        sig = inspect.signature(target.forward)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    positional = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if positional and positional[0].name == "self":
        positional = positional[1:]
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    return len(positional) > 1 and len(positional) >= n_inputs


def model_handler(models: Any) -> Dict[str, nn.Module]:
    r"""Validate models and convert them to a named dictionary.

    A single model gets the key ``'model_1'``. A list, set, or tuple gets keys
    ``'model_1'``, ``'model_2'``, and so on. A mapping is copied, not mutated.
    Invalid entries are skipped with a ``UserWarning``.

    Args:
        models (Union[nn.Module, list, set, tuple, dict]): Model or collection
            of models.

    Returns:
        Dict[str, nn.Module]: Mapping of model names to valid PyTorch models.

    Raises:
        TypeError: If ``models`` has an unsupported type.

    Examples:
        >>> models = model_handler(nn.Linear(2, 2))
        >>> list(models)
        ['model_1']
    """
    if isinstance(models, nn.Module):
        return {'model_1': models}
    elif isinstance(models, (list, set, tuple)):
        models = {'model_' + str(idx + 1): model for idx, model in enumerate(models)}
    elif isinstance(models, Mapping):
        models = dict(models)
    else:
        raise TypeError(
            f"Expected dict, list, set, tuple, or torch.nn.Module, got {type(models).__name__}."
        )

    invalids = []
    for k, v in models.items():
        if not isinstance(v, nn.Module):
            warnings.warn(
                f"Provided model '{k}' is not a valid torch.nn.Module (got {type(v).__name__}); skipping it.",
                UserWarning,
                stacklevel=2,
            )
            invalids.append(k)

    for i in invalids:
        del models[i]

    return models

def input_handler(models: Dict[str, nn.Module], inputs: Any, auto_unpacking: bool = True) -> Dict[str, Any]:
    r"""Validate inputs and map them to model names.

    This function changes ``models`` in place. It may remove models that have no
    input, and it may replace a model with a :class:`model_wrapper`. With
    ``auto_unpacking=True``, models that take ``**inputs`` are wrapped, and
    multi-input models with several forward arguments get
    ``unpack_positional=True``.

    Args:
        models (Dict[str, nn.Module]): Named models. Changed in place.
        inputs (Any): Tensor, mapping, list, tuple, set, or string. Must not be
            ``None``.
        auto_unpacking (bool, optional): If ``True``, wrap models for keyword or
            positional unpacking as needed. Defaults to ``True``.

    Returns:
        Dict[str, Any]: Mapping from each remaining model name to its input.

    Raises:
        TypeError: If ``inputs`` is ``None`` or has an unsupported type.

    Examples:
        >>> models = model_handler(nn.Linear(2, 2))
        >>> inputs = input_handler(models, torch.randn(1, 2))
        >>> list(inputs)
        ['model_1']
    """
    if inputs is None:
        raise TypeError(
            "inputs must not be None; provide a tensor, mapping, list, tuple, set, or string."
        )
    _tf_def_inp_keys = (
        'input_ids',
        'attention_mask',
        'token_type_ids',
        'position_ids',
        'inputs_embeds',
        'pixel_values',
        'input_features',
    )
    if isinstance(inputs, (torch.Tensor, list, tuple, set, str)):
        inputs = convert_to_multi_input(models.keys(), inputs)

    elif isinstance(inputs, Mapping):
        is_single_mapping = (
            bool(models)
            and bool(inputs)
            and not any(k in models for k in inputs.keys())
            and (
                any(k in _tf_def_inp_keys for k in inputs.keys())
                or not isinstance(inputs, dict)
                or any(_is_unpacking_wrapper(m) for m in models.values())
            )
        )
        if is_single_mapping:
            inputs = convert_to_multi_input(models.keys(), dict(inputs))
        else:
            inputs = dict(inputs)  # shallow copy to avoid mutating caller dict
            invalids = []
            for k in models.keys():
                if k not in inputs:
                    warnings.warn(
                        f"No input provided for model '{k}'; skipping it.",
                        UserWarning,
                        stacklevel=2,
                    )
                    invalids.append(k)
            for i in invalids:
                del models[i]
    else:
        raise TypeError(
            f"Expected Mapping, list, tuple, set, str, or torch.Tensor, got {type(inputs).__name__}."
        )

    if not auto_unpacking:
        return inputs

    for model_idx in list(models.keys()):
        if isinstance(inputs[model_idx], Mapping):
            if (
                any(key in _tf_def_inp_keys for key in inputs[model_idx].keys())
                and not isinstance(models[model_idx], model_wrapper)
            ):
                models[model_idx] = reconstruct_model(models[model_idx])
                logging.getLogger("pteval").info(
                    "The model [%s] has been reconstructed.", str(model_idx)
                )
        elif isinstance(inputs[model_idx], (tuple, list)):
            current = models[model_idx]
            already_positional = isinstance(current, model_wrapper) and bool(
                getattr(current, "unpack_positional", False)
            )
            if (
                not already_positional
                and not isinstance(current, model_wrapper)
                and _forward_accepts_multiple_positional(current, len(inputs[model_idx]))
            ):
                models[model_idx] = model_wrapper(
                    current, unpack_inputs=False, unpack_positional=True
                )

    return inputs

def device_handler(input_devices: Any = None) -> List[str]:
    r"""Validate device names and normalize aliases.

    Args:
        input_devices (Union[str, torch.device, Iterable[Union[str, torch.device]], None]):
            Device or devices to validate. If ``None``, return CPU and the first
            available accelerator.

    Returns:
        List[str]: Lowercase validated device names without duplicates.

    Raises:
        ValueError: If the device list is empty or a device is not available.

    Examples:
        >>> device_handler('cuda:1')
        ['cuda:1']
        >>> device_handler(['CUDA:0', 'cuda:1'])
        ['cuda:0', 'cuda:1']
        >>> device_handler(torch.device('cpu'))
        ['cpu']
    """
    if input_devices is None:
        return get_available_devices(False)  # CPU + first available accelerator

    all_devices = get_available_devices(True)
    if isinstance(input_devices, (str, torch.device)):
        input_devices = [str(input_devices).lower()]
    else:
        input_devices = [str(item).lower() for item in input_devices]
    if not input_devices:
        raise ValueError("At least one device must be specified.")

    normalized: List[str] = []
    for dev in input_devices:
        if dev == "cuda" and "cuda:0" in all_devices:
            dev = "cuda:0"
        elif dev == "cuda:0" and "cuda:0" not in all_devices and "cuda" in all_devices:
            dev = "cuda"
        elif dev == "xpu" and "xpu" not in all_devices and "xpu:0" in all_devices:
            dev = "xpu:0"
        elif dev == "xpu:0" and "xpu:0" not in all_devices and "xpu" in all_devices:
            dev = "xpu"
        elif dev == "mps" and "mps" not in all_devices and "mps:0" in all_devices:
            dev = "mps:0"
        elif dev == "mps:0" and "mps:0" not in all_devices and "mps" in all_devices:
            dev = "mps"

        if dev not in all_devices:
            raise ValueError(
                f"Device '{dev}' is not recognized or available. Available devices: {all_devices}"
            )
        if dev not in normalized:
            normalized.append(dev)

    return normalized

def metrics_handler(
    input_metrics: Optional[Union[str, Iterable[str]]],
    input_devices: Optional[List[str]] = None,
) -> Dict[str, Any]:
    r"""Validate metric names for the selected devices and environment.

    Args:
        input_metrics (Union[str, Iterable[str], None]): Metric name or names.
            If ``None``, choose all available metrics for ``input_devices``.
        input_devices (Optional[List[str]]): Validated device names. If
            ``None``, use :func:`device_handler` defaults.

    Returns:
        Dict[str, Any]: Ordered mapping of valid metric names to ``None``.

    Raises:
        ValueError: If no metric is given, no valid metric remains, or a
            metric/provider combination is invalid.

    Examples:
        >>> metrics_handler('num_par')
        {'num_par': None}
    """
    if input_devices is None:
        input_devices = device_handler(None)

    available_metrics = get_available_metrics()
    has_eval_cuda = any("cuda" in i for i in input_devices)
    has_eval_mps = any("mps" in i for i in input_devices)
    has_eval_xpu = any("xpu" in i for i in input_devices)
    out_metrics: List[str] = []

    if input_metrics is None:
        if devices.cpu in input_devices:
            out_metrics.extend(metrics._all_cpu_metrics)
        if has_eval_cuda:
            out_metrics.extend(metrics._all_cuda_metrics)
        if has_eval_xpu:
            out_metrics.extend(metrics._all_xpu_metrics)
        if has_eval_mps:
            out_metrics.extend(metrics._all_mps_metrics)
        unique_list = list(dict.fromkeys(out_metrics))
        out_metrics = [i for i in unique_list if i in available_metrics]
    else:
        if isinstance(input_metrics, str):
            input_metrics = [input_metrics.lower()]
        else:
            input_metrics = list(flatten_iter(input_metrics))
        if len(input_metrics) == 0:
            raise ValueError("You must provide at least one metric to evaluate.")

        unique_list = list(dict.fromkeys(str(i).lower() for i in input_metrics))

        throughput_metrics = {"throughput", "throughput_cpu", "throughput_gpu"}
        for m in unique_list:
            if m not in metrics._all_metrics:
                warnings.warn(
                    f"The metric '{m}' is not a recognized metric.",
                    UserWarning,
                    stacklevel=2,
                )
            elif m not in available_metrics and m not in throughput_metrics:
                warnings.warn(
                    f"The metric '{m}' is not available in the current environment.",
                    UserWarning,
                    stacklevel=2,
                )
            elif (
                (has_eval_cuda and m in metrics._all_cuda_metrics)
                or (devices.cpu in input_devices and m in metrics._all_cpu_metrics)
                or (has_eval_mps and m in metrics._all_mps_metrics)
                or (has_eval_xpu and m in metrics._all_xpu_metrics)
                or (m == "throughput")
                or (m == "throughput_cpu" and devices.cpu in input_devices)
                or (
                    m == "throughput_gpu"
                    and (has_eval_cuda or has_eval_mps or has_eval_xpu)
                )
            ):
                out_metrics.append(m)
            else:
                warnings.warn(
                    f"The metric '{m}' was skipped due to device configuration.",
                    UserWarning,
                    stacklevel=2,
                )

    if len(out_metrics) == 0:
        raise ValueError(
            "No valid or available metrics found for the selected device configuration."
        )

    return {i: None for i in out_metrics}
