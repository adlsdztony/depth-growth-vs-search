"""Function-preserving bottleneck tail: h + U ReLU(D h), U initially zero."""
import torch
from torch import nn


class ResidualTail(nn.Module):
    def __init__(self, width, rank, *, device=None, dtype=None):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(rank, width, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            self.up.weight.zero_()

    def forward(self, x):
        return x + self.up(self.down(x).relu())
