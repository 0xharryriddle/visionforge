"""Name-based registry of model backends.

Backends register themselves with :func:`register_backend`. The registry is open: a project
can register its own backend from inside its folder without touching ``core/``.
"""

from __future__ import annotations

from collections.abc import Callable

from core.config import ModelConfig
from core.models.base import Segmenter

BackendFactory = Callable[[ModelConfig], Segmenter]

_BACKENDS: dict[str, BackendFactory] = {}


def register_backend(name: str) -> Callable[[BackendFactory], BackendFactory]:
    """Class decorator: make a backend buildable as ``model.backend: <name>``.

    The decorated callable receives the :class:`~core.config.ModelConfig` and returns a
    :class:`~core.models.base.Segmenter`.
    """

    def decorator(factory: BackendFactory) -> BackendFactory:
        _BACKENDS[name] = factory
        return factory

    return decorator


def available_backends() -> list[str]:
    return sorted(_BACKENDS)


def build_segmenter(config: ModelConfig) -> Segmenter:
    """Instantiate the backend named by ``config.backend``."""
    try:
        factory = _BACKENDS[config.backend]
    except KeyError:
        raise ValueError(
            f"Unknown model backend {config.backend!r}. Available: {available_backends()}"
        ) from None
    return factory(config)
