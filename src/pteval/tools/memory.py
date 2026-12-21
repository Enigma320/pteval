from __future__ import annotations

import warnings
from contextlib import nullcontext
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn

from ..utils import (
    classify_pt_error,
    fancy_printer,
    get_model_device,
    input_handler,
    model_handler,
    push_to_device,
)
from ..utils import device as device_utils
from .config import auto_update_defaults, tools_cfg


@auto_update_defaults
def get_gpu_mem_usage(models: Union [Dict[str, nn.Module], List[nn.Module], nn.Module],
                      inputs: Optional[Union [Dict[str, torch.Tensor], List [torch.Tensor], torch.Tensor]] = None,
                      fancy_print: bool = tools_cfg.fancy_print,
                      device: Union[str, torch.device] = "cuda:0",
                      peak: bool = False,
                      use_amp: bool = False,
                      amp_dtype: Optional[torch.dtype] = None,
                      reserved: bool = False,
                      **kwargs) -> Dict[str, Union[int, str]]:

    r"""Measure GPU memory usage during inference in bytes.

    Args:
        models (Union[Dict[str, nn.Module], List[nn.Module], nn.Module]):
            One model, a list of models, or a dictionary of named models.
        inputs (Optional[Union[Dict[str, torch.Tensor], List[torch.Tensor], torch.Tensor]]):
            Inputs for the model(s). If ``None``, the forward pass is skipped.
            Defaults to ``None``.
        fancy_print (bool, optional): If ``True``, print a formatted table.
            Defaults to ``tools_cfg.fancy_print``.
        device (Union[str, torch.device], optional): CUDA device to use.
            Defaults to ``"cuda:0"``.
        peak (bool, optional): If ``True``, report peak memory allocated during
            model loading and the forward pass via
            ``torch.cuda.max_memory_allocated``. If ``False``, report resident
            memory after the forward pass. Defaults to ``False``.
        use_amp (bool, optional): If ``True``, run the forward pass inside
            ``torch.autocast``. Defaults to ``False``.
        amp_dtype (Optional[torch.dtype]): Autocast dtype. If ``None``, uses
            ``torch.float16`` on CUDA. Defaults to ``None``.
        reserved (bool, optional): If ``True``, measure allocator reserved
            memory (``torch.cuda.memory_reserved``, or
            ``torch.cuda.max_memory_reserved`` with ``peak=True``) instead of
            active memory held by tensors. Defaults to ``False``.
        **kwargs (Any): Extra options filled by ``@auto_update_defaults``.

    Returns:
        Dict[str, Union[int, str]]: Model name to GPU memory usage in raw
        bytes, or an error tag such as ``"OutOfMem"`` when OOM handling is
        enabled. Display helpers such as :func:`pteval.evaluate_models` scale
        bytes with IEC binary units (powers of 1024: KiB, MiB, GiB, TiB).

    Raises:
        RuntimeError: If CUDA is not available or autocast is not supported.
        ValueError: If ``device`` is not a CUDA device, if ``amp_dtype`` is
            invalid, or if a model is spread across multiple devices.

    Note:
        By default, usage is the model memory plus one input forward pass. If
        ``inputs`` is ``None``, the forward pass is skipped. Inputs already on
        the target CUDA device before the call are included in
        ``pre_allocated`` and excluded from the returned delta. Only
        single-device models are supported. Sharded models, for example
        Hugging Face ``device_map="auto"`` models with parameters on more than
        one device, raise ``ValueError``.

    Examples:
        >>> get_gpu_mem_usage(nn.Linear(5, 20), fancy_print=False)
        {'model_1': 1024}
        >>> get_gpu_mem_usage(nn.Linear(5, 20), torch.randn(10, 5), peak=True, fancy_print=False)
        {'model_1': 3072}
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. A CUDA-enabled GPU is required for get_gpu_mem_usage()."
        )

    device = str(device).lower()
    torch_dev = torch.device(device)
    if torch_dev.type != "cuda":
        raise ValueError(f"Expected a CUDA device, but got '{device}'.")
    _amp_ctx = device_utils._make_amp_ctx(torch_dev.type, use_amp, amp_dtype)

    cuda_device_count = torch.cuda.device_count()
    if (
        torch_dev.index is not None
        and cuda_device_count > 0
        and torch_dev.index >= cuda_device_count
    ):
        raise ValueError(
            f"CUDA device index {torch_dev.index} is out of range; "
            f"found {cuda_device_count} CUDA device(s)."
        )
    cuda_device_idx = (
        torch_dev.index if torch_dev.index is not None else torch.cuda.current_device()
    )
    cuda_ctx = (
        torch.cuda.device(cuda_device_idx)
        if cuda_device_count > 1
        else nullcontext()
    )

    if kwargs["handle_args"]:
        models = model_handler(models)
    if inputs is None:
        inputs = {k: None for k in models.keys()}
    elif kwargs["handle_args"]:
        inputs = input_handler(models, inputs, kwargs["auto_unpacking"])

    for model_id, model in models.items():
        model_devices = {
            t.device
            for t in list(model.parameters()) + list(model.buffers())
            if t.device.type != "cpu"
        }
        if len(model_devices) > 1:
            dev_list = ", ".join(sorted(str(d) for d in model_devices))
            raise ValueError(
                f"Model '{model_id}' spans multiple devices ({dev_list}). "
                "get_gpu_mem_usage supports only single-device models. "
                "Move the model to one device before measuring."
            )

    out: Dict[str, Union[int, str]] = {}
    for id, model in models.items():
        prev_training = model.training
        orig_device = get_model_device(model)
        model.cpu()
        model.eval()
        inp_dev = None

        with cuda_ctx:
            torch.cuda.synchronize(cuda_device_idx)
            torch.cuda.empty_cache()
            pre_allocated = (
                torch.cuda.memory_reserved(cuda_device_idx)
                if reserved
                else torch.cuda.memory_allocated(cuda_device_idx)
            )

            if peak:
                torch.cuda.reset_peak_memory_stats(cuda_device_idx)
            output = None
            try:
                model.to(device)
                if inputs[id] is not None:
                    inp_dev = push_to_device(inputs[id], device)
                    with torch.no_grad(), _amp_ctx():
                        output = model(inp_dev)
                torch.cuda.synchronize(cuda_device_idx)
                if peak:
                    post_allocated = (
                        torch.cuda.max_memory_reserved(cuda_device_idx)
                        if reserved
                        else torch.cuda.max_memory_allocated(cuda_device_idx)
                    )
                else:
                    post_allocated = (
                        torch.cuda.memory_reserved(cuda_device_idx)
                        if reserved
                        else torch.cuda.memory_allocated(cuda_device_idx)
                    )
                out[id] = max(0, post_allocated - pre_allocated)
            except RuntimeError as e:
                err_type = classify_pt_error(e)
                if kwargs["ignore_oom"] and err_type == "OutOfMem":
                    warnings.warn(
                        f"CUDA OOM while measuring GPU memory for model '{id}'.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    out[id] = err_type
                else:
                    raise
            finally:
                if output is not None:
                    output = None
                inp_dev = None
                model.cpu()
                torch.cuda.empty_cache()
                if orig_device is not None and orig_device.type != "cpu":
                    try:
                        model.to(orig_device)
                    except RuntimeError as restore_err:
                        if classify_pt_error(restore_err) == "OutOfMem":
                            warnings.warn(
                                f"Could not restore model '{id}' to {orig_device} due to CUDA OOM; left on CPU.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            model.cpu()
                        else:
                            raise
                model.train(prev_training)
    if fancy_print:
        title = "Peak GPU Memory (bytes)" if peak else "GPU Memory (bytes)"
        fancy_printer(out, title=title)
    return out
