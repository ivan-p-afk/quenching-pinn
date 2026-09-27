"""Решатели qpinn: эталонный FEM и вспомогательные аналитические решения."""

from __future__ import annotations

from .analytical import cylinder_1d_analytic
from .fem_solver import FEMSolver, Result

__all__ = ["FEMSolver", "Result", "cylinder_1d_analytic"]
