"""Lazy delegation shim for the Euler physics adapter.

The external ``euler_unisim`` package is imported only when ``EulerBackend``
is constructed so importing :mod:`unisim` never pulls the Euler runtime.
"""

from __future__ import annotations

from typing import Any, cast

from unisim.backend.base import SimBackend
from unisim.errors import OptionalDependencyError


def _load_euler_backend_class() -> type[Any]:
    try:
        from euler_unisim.backend import EulerSimBackend
    except ImportError as exc:
        raise OptionalDependencyError(
            "Euler backend requires the optional 'euler_unisim' package "
            "(install with `pip install unisim-core[euler]` or `euler-unisim`)."
        ) from exc
    return cast(type[Any], EulerSimBackend)


class EulerBackend:
    """Lazy entry point constructing ``euler_unisim.backend.EulerSimBackend``."""

    backend_type = "euler"

    def __new__(cls, *args: Any, **kwargs: Any) -> SimBackend:
        backend_cls = _load_euler_backend_class()
        return cast(SimBackend, backend_cls(*args, **kwargs))


__all__ = ["EulerBackend"]
