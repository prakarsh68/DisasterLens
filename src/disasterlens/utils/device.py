"""Device selection: CUDA when available, then Apple MPS, else CPU."""

from __future__ import annotations


def get_device(pref: str = "auto"):
    """Return a `torch.device` for `pref` in {auto, cpu, cuda, mps}; auto picks the best available."""
    import torch

    pref = (pref or "auto").lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(pref)
