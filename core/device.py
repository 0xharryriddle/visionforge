"""Pick the inference device: GPU when it really works, otherwise CPU."""

from __future__ import annotations

import warnings


def select_device(prefer: str = "auto") -> str:
    """Return a torch device string.

    ``prefer="auto"`` picks ``cuda:0`` if a CUDA GPU is usable, then Apple ``mps``, then
    ``cpu``. Any other value (``"cpu"``, ``"cuda:1"``, ...) is returned unchanged.
    """
    if prefer != "auto":
        return prefer

    import torch

    if torch.cuda.is_available():
        try:
            # A GPU can be visible but unsupported by the installed wheel; prove it works.
            (torch.zeros(1, device="cuda:0") + 1).item()
            return "cuda:0"
        except Exception as error:  # noqa: BLE001 - any CUDA failure means "use the CPU"
            warnings.warn(f"CUDA is visible but unusable ({error}); using CPU.", stacklevel=2)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
