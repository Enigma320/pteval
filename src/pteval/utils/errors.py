"""Forward-pass error classification and per-model error probes.

Turns common PyTorch failures such as CUDA out-of-memory, dtype mismatch, and
shape mismatch into short tags. Runs one forward pass per model to collect
those tags, so callers can skip or report broken models.

Key entry points: :func:`classify_pt_error`, :func:`forward_errors`, and
:func:`get_error_types_of_models`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Union

import torch
import torch.nn as nn

from .formatting import cprint


def classify_pt_error(err: Union[Exception, str]) -> str:
    """Classify common PyTorch forward-pass errors into short tags.

    Args:
        err (Union[Exception, str]): Exception instance or error message.

    Returns:
        str: One of ``"OutOfMem"``, ``"DevErr"``, ``"DtypeErr"``,
        ``"BadShape"``, ``"BadArgs"``, or ``"ERROR"``.

    Examples:
        >>> classify_pt_error(RuntimeError("CUDA out of memory"))
        'OutOfMem'
        >>> classify_pt_error("size mismatch")
        'BadShape'
    """
    # Safely check OOM exception classes added in newer PyTorch versions (1.13+ / 2.x)
    oom_classes = tuple(
        cls for cls in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        )
        if cls is not None
    )
    if oom_classes and isinstance(err, oom_classes):
        return "OutOfMem"

    msg = str(err).lower()

    if "out of memory" in msg:
        return "OutOfMem"
    if any(k in msg for k in (
        "same device",
        "weight type",
        "different devices",
        "device type",
    )):
        return "DevErr"
    if any(k in msg for k in (
        "scalar type",
        "same dtype",
        "expected dtype",
        "not implemented for",
    )):
        return "DtypeErr"
    if any(k in msg for k in (
        "size mismatch",
        "expected input",
        "shapes cannot be multiplied",
        "size of tensor",
        "dimension",
        "channels",
    )):
        return "BadShape"
    if isinstance(err, TypeError) or any(k in msg for k in (
        "unhashable",
        "argument",
        "missing",
        "unexpected keyword",
    )):
        return "BadArgs"

    return "ERROR"


def forward_errors(model: nn.Module, inputs: Any, verbose: bool = False) -> Union[bool, str]:
    r"""
    Run a forward pass of a model with the given input and classify any error.

    Args:
        model (torch.nn.Module): The PyTorch model to be tested.
        inputs (Any): The input passed to the model. Can be a tensor or a structure
            supported by the model (e.g., a dictionary for ``model(**inputs)``).
        verbose (bool, optional): If ``True``, print the full error message.
            Defaults to ``False``.

    Returns:
        Union[bool, str]: ``False`` if the forward pass succeeds. Otherwise, a short
        error tag from :func:`classify_pt_error` (e.g., ``"OutOfMem"``, ``"BadShape"``).

    Examples:
        >>> model = nn.Linear(2, 2)
        >>> forward_errors(model, torch.randn(1, 2))
        False
        >>> forward_errors(model, torch.randn(1, 3))
        'BadShape'
    """

    prev_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            y = model(inputs)
            del y
        return False
    except Exception as e:
        if verbose:
            cprint.error(str(e))
        return classify_pt_error(e)
    finally:
        model.train(prev_training)


def get_error_types_of_models(
    models: Dict[str, nn.Module],
    inputs: Dict[str, Any],
    type_of_err: str = "OutOfMem",
    verbose: bool = False,
) -> List[str]:
    r"""
    Return the names of the models whose forward pass fails with the given error tag.

    Args:
        models (Dict[str, nn.Module]): Mapping from model names to models.
        inputs (Dict[str, Any]): Mapping from model names to inputs.
        type_of_err (str, optional): Error tag to select, for example
            ``"OutOfMem"``. Defaults to ``"OutOfMem"``.
        verbose (bool, optional): If ``True``, print the full error message for
            failures. Defaults to ``False``.

    Returns:
        List[str]: Names of the models that fail with ``type_of_err``.
    """
    r = {}
    for model_name in models.keys():
        err = forward_errors(models[model_name], inputs[model_name], verbose=verbose)
        if err:
            r.update({model_name: err})

    return [k for k, v in r.items() if v==type_of_err]
