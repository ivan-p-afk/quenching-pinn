"""План эксперимента (DOE): таблица прогонов 11 сценариев × 20 = 220.

run00 каждого сценария — номинал (центральные значения факторов); run01..N-1 —
вариации по латинскому гиперкубу. Детерминировано по seed из configs/doe.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import qmc

from ..physics.config import kelvin_to_celsius, load_scenarios, load_yaml


@dataclass(frozen=True)
class RunSpec:
    """Параметры одного прогона DOE."""

    run_id: str
    scenario: str
    medium: str
    zonal: bool
    bath_C: float
    T0_C: float
    transfer_s: float
    htc_scale: float
    noise_sigma_C: float
    nominal: bool
    seed: int


def build_design(relative_path: str = "configs/doe.yaml", seed: int | None = None) -> tuple[list[RunSpec], dict]:
    """Построить таблицу прогонов DOE (детерминированно по seed).

    run00 каждого сценария — номинал; run01..N-1 — вариации (латинский гиперкуб по
    4 непрерывным факторам + шум σ из списка). Возвращает (список RunSpec, конфиг doe).
    """
    doe = load_yaml(relative_path)
    scenarios = load_scenarios()
    design, factors = doe["design"], doe["factors"]
    n_runs = int(design["n_runs_per_scenario"])
    base_seed = int(design["seed"] if seed is None else seed)
    cont = {
        "T0_C": factors["T0_C"], "transfer_s": factors["transfer_s"],
        "htc_scale": factors["htc_scale"], "bath_offset_C": factors["bath_offset_C"],
    }
    names = list(cont)
    sigmas = factors["noise_sigma_C"]
    runs: list[RunSpec] = []
    for si, sc in enumerate(scenarios):
        bath_nom = kelvin_to_celsius(sc.bath)
        u = qmc.LatinHypercube(d=len(names), seed=base_seed + si).random(n=n_runs)
        cols = {nm: cont[nm]["min"] + u[:, k] * (cont[nm]["max"] - cont[nm]["min"])
                for k, nm in enumerate(names)}
        for r in range(n_runs):
            if r == 0:
                vals = {nm: float(cont[nm]["nominal"]) for nm in names}
                sigma, nominal = 1.0, True
            else:
                vals = {nm: float(cols[nm][r]) for nm in names}
                sigma, nominal = float(sigmas[r % len(sigmas)]), False
            runs.append(RunSpec(
                run_id=f"{sc.name}_run{r:02d}", scenario=sc.name, medium=sc.medium,
                zonal=sc.zonal, bath_C=round(bath_nom + vals["bath_offset_C"], 3),
                T0_C=round(vals["T0_C"], 3), transfer_s=round(vals["transfer_s"], 3),
                htc_scale=round(vals["htc_scale"], 4), noise_sigma_C=sigma,
                nominal=nominal, seed=base_seed + si * 1000 + r,
            ))
    return runs, doe
