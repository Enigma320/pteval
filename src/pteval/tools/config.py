from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from inspect import signature
from typing import Any, Callable, Dict, Iterator, TypeVar

F = TypeVar("F", bound=Callable)

class tools_cfg:

    r"""Global settings for the tool functions.

    Settings are ``fancy_print`` (bool, default ``True``), ``precision`` (int,
    default ``3``), ``auto_unit`` (bool, default ``True``), ``ignore_oom``
    (bool, default ``True``), ``auto_unpacking`` (bool, default ``True``), and
    ``handle_args`` (bool, default ``True``).

    ``auto_unit`` converts values to units such as K, M, B, ns, µs, and ms.
    ``ignore_oom`` reports CUDA out-of-memory errors instead of raising them.
    ``auto_unpacking`` wraps models that take ``**inputs``. ``handle_args``
    standardizes inputs and models for pteval tools.

    Examples:
        Restore all defaults::

            >>> tools_cfg.reset()

        Change settings for one block::

            >>> with tools_cfg.override(precision=5, fancy_print=False):
            ...     pass  # settings are restored after the block
    """
    fancy_print:    bool = True
    precision:      int = 3
    auto_unit:      bool = True
    ignore_oom:     bool = True
    auto_unpacking: bool = True
    handle_args:    bool = True

    _defaults: Dict[str, Any] = {
        "fancy_print": True,
        "precision": 3,
        "auto_unit": True,
        "ignore_oom": True,
        "auto_unpacking": True,
        "handle_args": True,
    }

    @classmethod
    def reset(cls) -> None:
        """Restore all global tool settings to their default values."""
        for key, value in cls._defaults.items():
            setattr(cls, key, value)

    @classmethod
    @contextmanager
    def override(cls, **kwargs: Any) -> Iterator["type[tools_cfg]"]:
        """Temporarily override global tool settings.

        Settings are restored to their previous values when the block exits,
        including when an exception is raised.

        Args:
            **kwargs: Setting names and values, for example ``precision=4``.

        Raises:
            TypeError: If an unknown setting name is given.

        Examples:
            >>> with tools_cfg.override(precision=4):
            ...     pass
        """
        unknown = [key for key in kwargs if key not in cls._defaults]
        if unknown:
            raise TypeError(
                f"Unknown tools_cfg setting(s): {', '.join(sorted(unknown))}."
            )
        previous = {key: getattr(cls, key) for key in kwargs}
        for key, value in kwargs.items():
            setattr(cls, key, value)
        try:
            yield cls
        finally:
            for key, value in previous.items():
                setattr(cls, key, value)

def auto_update_defaults(func):
    @wraps(func) #Preserving the Original Function’s metadata
    def wrapper(*args, **kwargs):
        #for solving error " ___ got multiple values for argument ___"
        sig = signature(func)
        bound_args = sig.bind_partial(*args, **kwargs).arguments.keys()

        defaults = {
            'auto_unpacking': tools_cfg.auto_unpacking,
            'fancy_print': tools_cfg.fancy_print,
            'handle_args': tools_cfg.handle_args,
            'ignore_oom': tools_cfg.ignore_oom,
            'auto_unit': tools_cfg.auto_unit,
            'precision': tools_cfg.precision
        }

        for key, value in defaults.items():
            if key not in kwargs.keys() and key not in bound_args:
                kwargs[key] = value

        return func(*args, **kwargs)
    return wrapper
