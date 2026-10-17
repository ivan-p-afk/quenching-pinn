"""PINN-сеть: вход (r,t) [или (r,z,t)] нормированные -> выход T (нормированный)."""

from __future__ import annotations

import torch
from torch import nn


class PINN(nn.Module):
    """Полносвязная сеть layers×hidden с tanh.

    ``in_features`` — размерность входа: 2 для 1D-радиальной задачи (r, t),
    3 — для 2D-осесимметричной (r, z, t) (задел под M5). Выход один — T.
    """

    def __init__(self, hidden: int = 64, layers: int = 6, in_features: int = 2) -> None:
        super().__init__()
        self.in_features = int(in_features)
        mods: list[nn.Module] = [nn.Linear(self.in_features, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.Tanh()]
        mods += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, *coords: torch.Tensor) -> torch.Tensor:
        """Прямой проход: нормированные координаты (2 или 3 шт.) -> нормированная T."""
        x = torch.stack(list(coords), dim=-1)
        return self.net(x).squeeze(-1)
