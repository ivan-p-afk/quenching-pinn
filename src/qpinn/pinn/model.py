"""PINN-сеть: вход (r,t) нормированные -> выход T (нормированный)."""

from __future__ import annotations

import torch
from torch import nn


class PINN(nn.Module):
    """Полносвязная сеть layers×hidden с tanh: (r_hat, t_hat) -> T_hat."""

    def __init__(self, hidden: int = 64, layers: int = 6) -> None:
        super().__init__()
        mods: list[nn.Module] = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.Tanh()]
        mods += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, r_hat: torch.Tensor, t_hat: torch.Tensor) -> torch.Tensor:
        """Прямой проход: нормированные координаты -> нормированная температура."""
        x = torch.stack([r_hat, t_hat], dim=-1)
        return self.net(x).squeeze(-1)
