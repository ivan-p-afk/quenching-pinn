"""Тесты зон кипения: boiling_zones (numpy) и losses2d._htc_zones (torch)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qpinn.physics.boiling_zones import htc_by_z, load_boiling_zones, zone_for_z


def test_load_boiling_zones() -> None:
    """Загружаются 2 зоны с корректными границами по z (м)."""
    zones = load_boiling_zones()
    assert len(zones) == 2
    assert zones[0].z_min == pytest.approx(0.0) and zones[0].z_max == pytest.approx(0.04)
    assert zones[1].z_max == pytest.approx(0.1)


def test_zone_for_z() -> None:
    """zone_for_z выбирает зону по координате z."""
    zones = load_boiling_zones()
    assert zone_for_z(0.01, zones).name == "film_stable"
    assert zone_for_z(0.06, zones).name == "film_break_nucleate"


def test_htc_by_z_shape_and_scalar() -> None:
    """htc_by_z: скаляр -> float, массив -> та же форма; h > 0."""
    zones = load_boiling_zones()
    Tb, dT = 293.15, 350.0
    Ts = Tb + dT
    single = htc_by_z(0.05, Ts, Tb, zones)
    assert isinstance(single, float) and single > 0.0
    z = np.array([[0.01, 0.06], [0.02, 0.08]])
    arr = htc_by_z(z, Ts, Tb, zones)
    assert arr.shape == z.shape and np.all(arr > 0.0)


def test_htc_by_z_higher_in_nucleate_zone() -> None:
    """При пике пузырькового кипения h во второй зоне выше (h_peak 6500 vs 1500)."""
    zones = load_boiling_zones()
    Tb = 293.15
    Ts = Tb + zones[0].params.nucleate.dT_peak  # ΔT = dT_peak
    h = htc_by_z(np.array([0.01, 0.06]), Ts, Tb, zones)
    assert float(h[1]) > float(h[0])


def test_losses2d_htc_zones() -> None:
    """losses2d._htc_zones выбирает кривую зоны по z (совпадает с _htc_torch зоны)."""
    from qpinn.pinn import losses2d as L2
    from qpinn.pinn.losses import _htc_torch

    zones = load_boiling_zones()
    Tb = 293.15
    Ts = torch.tensor([Tb + 350.0, Tb + 350.0], dtype=torch.float64)
    z = torch.tensor([0.01, 0.06], dtype=torch.float64)
    h = L2._htc_zones(z, Ts, Tb, zones)
    assert h.shape == (2,)
    assert float(h[1]) > float(h[0])
    h0 = _htc_torch(Ts[:1], Tb, zones[0].params)
    h1 = _htc_torch(Ts[1:], Tb, zones[1].params)
    assert torch.allclose(h[0], h0[0], rtol=1e-6)
    assert torch.allclose(h[1], h1[0], rtol=1e-6)
