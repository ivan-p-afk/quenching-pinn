"""Контракты (Design by Contract): проверки с понятными сообщениями на русском.

Каждая проверка при нарушении бросает ContractViolation (код, модуль, причина),
что блокирует расчёт. Контракты применяются в рантайме, а не только в тестах.

Единицы: acquisition-проверки — в °C (данные датчиков); solver-проверки — в К
(внутренние величины FEM); catalog — без температур.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


class ContractViolation(Exception):
    """Нарушение контракта: код + модуль + причина (на русском)."""

    def __init__(self, code: str, module: str, reason: str) -> None:
        self.code = code
        self.module = module
        self.reason = reason
        super().__init__(f"[{code}] ({module}): {reason}")


# ---------------------------- acquisition (°C) ----------------------------

def check_temperature_range(T, low: float = 20.0, high: float = 1000.0, module: str = "acquisition") -> None:
    """Температура датчиков в [low, high] °C, без NaN. Единицы — °C."""
    arr = np.asarray(T, dtype=float)
    if arr.size == 0:
        return
    if np.isnan(arr).any():
        raise ContractViolation("TEMP_NAN", module, "в данных датчиков есть NaN")
    if arr.min() < low or arr.max() > high:
        raise ContractViolation(
            "TEMP_RANGE", module,
            f"температура {arr.min():.1f}..{arr.max():.1f} °C выходит за [{low:.0f}, {high:.0f}] °C",
        )


def check_no_long_gaps(gap_mask, max_consecutive: int = 2, module: str = "acquisition") -> None:
    """Пропуски не длиннее max_consecutive подряд."""
    mask = np.asarray(gap_mask, dtype=bool)
    for k in range(mask.shape[0]):
        run = 0
        for g in mask[k]:
            run = run + 1 if g else 0
            if run > max_consecutive:
                raise ContractViolation(
                    "GAP_TOO_LONG", module,
                    f"датчик {k}: {run} пропусков подряд (допустимо ≤{max_consecutive})",
                )


def check_cooling_rate(times, measured, ref_values, sigma_C: float = 0.0, margin: float = 0.2,
                       max_exceed_frac: float = 0.01, module: str = "acquisition") -> None:
    """|dT/dt| ≤ (1+margin)·max|dT/dt| эталона + 6σ/dt (шумовой запас); ≤max_exceed_frac выбросов."""
    t = np.asarray(times, dtype=float)
    ref = np.asarray(ref_values, dtype=float)
    meas = np.asarray(measured, dtype=float)
    dt = float(np.median(np.diff(t)))
    ref_rate = np.abs(np.diff(ref, axis=1)) / dt
    meas_rate = np.abs(np.diff(meas, axis=1)) / dt
    noise_floor = 6.0 * float(sigma_C) / dt
    threshold = (1.0 + margin) * float(ref_rate.max()) + noise_floor
    exceed = float((meas_rate > threshold).mean())
    if exceed > max_exceed_frac:
        raise ContractViolation(
            "RATE_TOO_HIGH", module,
            f"доля отсчётов с |dT/dt| > {threshold:.0f} °C/с = {exceed:.1%} (допустимо ≤{max_exceed_frac:.1%})",
        )


def check_sensor_signal(times, measured, gap_mask, ref_values, sigma_C: float = 0.0, module: str = "acquisition") -> None:
    """Комплексная проверка данных датчиков (°C): диапазон, пропуски, скорость."""
    check_temperature_range(measured, module=module)
    check_no_long_gaps(gap_mask, module=module)
    check_cooling_rate(times, measured, ref_values, sigma_C=sigma_C, module=module)


# ---------------------------- solver (K) ----------------------------

def check_energy_balance(E_out: float, E0: float, E1: float, tol: float = 0.01, module: str = "solver") -> None:
    """Невязка энергобаланса |E_out − (E0−E1)| / |E0−E1| ≤ tol."""
    denom = abs(E0 - E1)
    if denom < 1e-12:
        return
    err = abs(E_out - (E0 - E1)) / denom
    if err > tol:
        raise ContractViolation("ENERGY_BALANCE", module, f"невязка энергобаланса {err:.2%} > {tol:.1%}")


def check_maximum_principle(T, T_min: float, T_max: float, tol: float = 1.0, module: str = "solver") -> None:
    """Принцип максимума: T ∈ [T_min−tol, T_max+tol]. Единицы — К."""
    arr = np.asarray(T, dtype=float)
    if arr.size and (arr.min() < T_min - tol or arr.max() > T_max + tol):
        raise ContractViolation(
            "MAX_PRINCIPLE", module,
            f"T ∈ [{arr.min():.1f}, {arr.max():.1f}] К выходит за [{T_min - tol:.1f}, {T_max + tol:.1f}] К",
        )


def check_phase_fractions(pearlite, martensite, austenite, tol: float = 1e-6, module: str = "solver") -> None:
    """Σf = 1 и каждая доля в [0, 1]."""
    p = np.asarray(pearlite, dtype=float)
    m = np.asarray(martensite, dtype=float)
    a = np.asarray(austenite, dtype=float)
    if ((p < -tol) | (p > 1 + tol) | (m < -tol) | (m > 1 + tol) | (a < -tol) | (a > 1 + tol)).any():
        raise ContractViolation("PHASE_RANGE", module, "доли фаз вне [0, 1]")
    dev = float(np.abs(p + m + a - 1.0).max())
    if dev > tol:
        raise ContractViolation("PHASE_SUM", module, f"Σf ≠ 1 (макс. отклонение {dev:.1e})")


# ---------------------------- catalog ----------------------------

def compute_checksum(sensor_path, fields: dict) -> str:
    """sha256 по данным (parquet датчиков + массивы полей) — детерминированно."""
    h = hashlib.sha256()
    h.update(Path(sensor_path).read_bytes())
    for name in sorted(fields):
        h.update(name.encode())
        h.update(np.asarray(fields[name], dtype="float32").tobytes())
    return h.hexdigest()


def check_unique_run_ids(df, module: str = "catalog") -> None:
    """run_id уникальны."""
    ids = list(df["run_id"])
    if len(ids) != len(set(ids)):
        dups = sorted({x for x in ids if ids.count(x) > 1})
        raise ContractViolation("DUP_RUN_ID", module, f"дублируются run_id: {dups[:5]}")


def check_files_exist(df, data_dir, module: str = "catalog") -> None:
    """Для каждого прогона существуют файлы датчиков и полей."""
    d = Path(data_dir)
    missing = [r["run_id"] for r in df.to_dict("records")
               if not ((d / r["sensor_path"]).exists() and (d / r["field_path"]).exists())]
    if missing:
        raise ContractViolation("FILES_MISSING", module, f"нет файлов у {len(missing)} прогонов, напр. {missing[:3]}")


def check_checksums(df, data_dir, module: str = "catalog") -> None:
    """checksum совпадает с пересчитанным по файлам."""
    import zarr

    d = Path(data_dir)
    bad = []
    for rec in df.to_dict("records"):
        g = zarr.open_group(str(d / rec["field_path"]), mode="r")
        fields = {name: np.asarray(g[name][:]) for name in ["T", "pearlite", "martensite", "austenite"]}
        if compute_checksum(d / rec["sensor_path"], fields) != rec["checksum"]:
            bad.append(rec["run_id"])
    if bad:
        raise ContractViolation("CHECKSUM_MISMATCH", module, f"checksum не совпал у {len(bad)} прогонов, напр. {bad[:3]}")


def check_storage_budget(data_dir, max_bytes: float = 1_000_000_000, module: str = "catalog") -> None:
    """Размер данных ≤ бюджета (по умолчанию 1 ГБ)."""
    d = Path(data_dir)
    total = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    if total > max_bytes:
        raise ContractViolation("STORAGE_BUDGET", module, f"размер {total / 1e9:.2f} ГБ > {max_bytes / 1e9:.1f} ГБ")


# ---------------------------- pinn ----------------------------

def check_pinn_input(x, lo: float, hi: float, module: str = "pinn") -> None:
    """Входные данные в диапазоне [lo, hi] и без NaN."""
    arr = np.asarray(x, dtype=float)
    if arr.size and (np.isnan(arr).any() or arr.min() < lo or arr.max() > hi):
        raise ContractViolation("PINN_INPUT_RANGE", module, f"вход вне [{lo}, {hi}]")


def check_checkpoint(state, module: str = "pinn") -> None:
    """Чекпоинт — словарь с ключами model/optimizer."""
    if not isinstance(state, dict) or "model" not in state or "optimizer" not in state:
        raise ContractViolation("CKPT_INVALID", module, "чекпоинт не содержит model/optimizer")


def check_pde_residual(residual, tol: float, module: str = "pinn") -> None:
    """Невязка PDE ≤ порога."""
    r = float(np.asarray(residual, dtype=float).mean())
    if r > tol:
        raise ContractViolation("PDE_RESIDUAL", module, f"невязка PDE {r:.2e} > {tol:.2e}")


def check_sensor_mae(mae, tol: float, module: str = "pinn") -> None:
    """MAE на датчиках ≤ порога, °C."""
    m = float(np.asarray(mae, dtype=float))
    if m > tol:
        raise ContractViolation("SENSOR_MAE", module, f"MAE {m:.3f} °C > {tol:.3f} °C")
