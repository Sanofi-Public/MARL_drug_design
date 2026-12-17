"""Helpers for packing per-agent data side by side in rollout tensors."""

import torch


def column_splitter(sizes, device, dim=-1):
    """Callable that moves a batch to ``device`` and splits it into ``sizes``."""
    sizes = list(sizes)

    def split(batch):
        return torch.split(batch.to(device), sizes, dim=dim)

    return split
