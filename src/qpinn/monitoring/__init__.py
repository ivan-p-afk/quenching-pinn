"""SPC-мониторинг (M7): карты Шухарта, CUSUM, имитация отказов датчиков."""

from __future__ import annotations

from . import cusum, fault_sim, shewhart

__all__ = ["shewhart", "cusum", "fault_sim"]
