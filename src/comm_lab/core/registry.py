"""Function export registry — marks functions/modules as exportable."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

_REGISTRY: dict[str, Callable[..., Any]] = {}


def exportable(name: str | None = None) -> Callable[[F], F]:
    """Decorator that registers a function as exportable for snapshots.

    Usage::

        @exportable("rrc_filter")
        def rrc_filter(sps, beta, span): ...

    Parameters
    ----------
    name:
        Optional human-readable key.  Defaults to the function's ``__name__``.
    """

    def decorator(fn: F) -> F:
        key = name if name is not None else fn.__name__
        _REGISTRY[key] = fn
        return fn

    return decorator


def get_registry() -> dict[str, Callable[..., Any]]:
    """Return a copy of the current export registry."""
    return dict(_REGISTRY)


def get_source(fn: Callable[..., Any]) -> str:
    """Return the source code of *fn* as a string."""
    return inspect.getsource(fn)


def snapshot_registry() -> dict[str, str]:
    """Return a mapping of registry key → source code for all exportable functions."""
    return {key: get_source(fn) for key, fn in _REGISTRY.items()}
