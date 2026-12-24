"""Global tool settings and the defaults-injection decorator.

Holds the :class:`tools_cfg` class with the shared defaults for printing,
precision, units, OOM handling, argument handling, and input unpacking.
:func:`auto_update_defaults` fills tool arguments from ``tools_cfg`` at call
time, so a changed default applies without editing each function.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from inspect import signature
from typing import Any, Callable, Dict, Iterator, Type, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])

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
        r"""Restore all global tool settings to their default values.

        Returns:
            None: This method does not return a value.

        Examples:
            >>> tools_cfg.precision = 8
            >>> tools_cfg.reset()
            >>> tools_cfg.precision
            3
        """
        for key, value in cls._defaults.items():
            setattr(cls, key, value)

    @classmethod
    @contextmanager
    def override(cls, **kwargs: Any) -> Iterator[Type[tools_cfg]]:
        """Temporarily override global tool settings.

        Settings are restored to their previous values when the block exits,
        including when an exception is raised.

        Args:
            **kwargs: Setting names and values, for example ``precision=4``.

        Returns:
            Iterator[Type[tools_cfg]]: Context manager yielding ``tools_cfg``.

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

def auto_update_defaults(func: F) -> F:
    """Fill global :class:`tools_cfg` defaults into ``func`` keyword arguments.

    Arguments already supplied by the caller, either positionally or by
    keyword, are kept unchanged so the wrapper does not raise duplicate
    argument errors.

    Args:
        func (F): Tool function to wrap.

    Returns:
        F: Wrapped function that keeps the metadata of ``func``.

    Examples:
        >>> @auto_update_defaults
        ... def demo(fancy_print=None, precision=None, **kwargs):
        ...     return fancy_print, precision
        >>> demo(precision=2)
        (True, 2)
    """
    sig = signature(func)

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound_args = sig.bind_partial(*args, **kwargs).arguments.keys()
        defaults = {
            'auto_unpacking': tools_cfg.auto_unpacking,
            'fancy_print': tools_cfg.fancy_print,
            'handle_args': tools_cfg.handle_args,
            'ignore_oom': tools_cfg.ignore_oom,
            'auto_unit': tools_cfg.auto_unit,
            'precision': tools_cfg.precision,
        }
        for key, value in defaults.items():
            if key not in kwargs and key not in bound_args:
                kwargs[key] = value
        return func(*args, **kwargs)

    return cast(F, wrapper)
