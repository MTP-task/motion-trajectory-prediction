"""Choosing the device that every experiment trains on."""

import torch


def resolve_device(device: str) -> str:
    """Turn "auto" into "cuda" when a GPU is available and into "cpu" otherwise."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
