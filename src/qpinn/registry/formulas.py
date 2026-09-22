"""Единый реестр формул проекта quenching-pinn.

Каждая формула — функция с docstring (обозначения, единицы, источник) и
атрибутом ``latex`` (строка LaTeX). Итерируемый словарь ``FORMULAS`` используется
генератором docs/physics_formulas.md и тестами. Изменение физики — только
синхронно с docs/physics_formulas.md (правило проекта).
"""

from __future__ import annotations

from typing import Callable

#: Реестр формул: имя -> функция (с атрибутом latex и docstring).
FORMULAS: dict[str, Callable[[], str]] = {}


def formula(latex: str) -> Callable[[Callable[[], str]], Callable[[], str]]:
    """Декоратор: регистрирует формулу и вешает на неё атрибут ``latex``."""

    def deco(func: Callable[[], str]) -> Callable[[], str]:
        func.latex = latex  # type: ignore[attr-defined]
        FORMULAS[func.__name__] = func
        return func

    return deco


@formula(
    r"\rho\, c_p\,\frac{\partial T}{\partial t} = "
    r"\frac{\partial}{\partial x}\!\left(\lambda\,\frac{\partial T}{\partial x}\right)"
    r" + Q_{\mathrm{lat}}"
)
def heat_equation_1d() -> str:
    """Одномерное уравнение теплопроводности.

    Обозначения и единицы: T — температура, К; t — время, с; x — координата, м;
    ρ — плотность, кг/м³; c_p — удельная теплоёмкость, Дж/(кг·К);
    λ — теплопроводность, Вт/(м·К); Q_lat — объёмная мощность латентного тепла, Вт/м³.
    Источник: дифференциальное уравнение Фурье с внутренним источником.
    """
    return heat_equation_1d.latex


@formula(
    r"\rho\, c_p\,\frac{\partial T}{\partial t} = "
    r"\frac{1}{r}\frac{\partial}{\partial r}\!\left(r\,\lambda\,\frac{\partial T}{\partial r}\right)"
    r" + \frac{\partial}{\partial z}\!\left(\lambda\,\frac{\partial T}{\partial z}\right)"
    r" + Q_{\mathrm{lat}}"
)
def heat_equation_2d_axisym() -> str:
    """Осесимметричное (2D) уравнение теплопроводности в цилиндре.

    Обозначения и единицы: r — радиальная координата, м; z — осевая координата, м;
    остальные — как в одномерном случае. Уравнение Фурье в цилиндрических
    координатах (r, z) при осевой симметрии.
    """
    return heat_equation_2d_axisym.latex


@formula(
    r"-\lambda\left.\frac{\partial T}{\partial n}\right|_{\Gamma} = "
    r"h(\Delta T)\,(T_s - T_\infty),\qquad \Delta T = T_s - T_\infty"
)
def boundary_condition_boiling() -> str:
    """Граничное условие 3-го рода с HTC по режимам кипения.

    Обозначения и единицы: n — внешняя нормаль; T_s — температура поверхности, К;
    T_∞ — температура ванны, К; ΔT — перегрев, К; h — коэффициент теплоотдачи,
    Вт/(м²·К) (зависит от режима кипения). Источник: закон Ньютона–Рихмана.
    """
    return boundary_condition_boiling.latex


@formula(r"T(\mathbf{x},\, t=0) = T_0")
def initial_condition() -> str:
    """Начальное условие (равномерный нагрев).

    Обозначения и единицы: T₀ — начальная температура, К; x — пространственная
    координата. Источник: постановка начально-краевой задачи теплопроводности.
    """
    return initial_condition.latex


@formula(
    r"f(t) = 1 - \exp\!\left(-k(T)\,t^{\,n}\right),\quad "
    r"k(T)=k_0\exp\!\left(-\frac{Q}{R\,T}\right);\qquad "
    r"\int_{0}^{t}\frac{\mathrm{d}t'}{\tau\big(T(t')\big)} = 1"
)
def jmak_scheil() -> str:
    """Диффузионное превращение: JMAK и правило аддитивности Шейля.

    Обозначения и единицы: f — доля превращённой фазы; t — время, с; n — показатель
    Аврами; k(T) — константа скорости, 1/с; k₀ — предэкспонента, 1/с; Q — энергия
    активации, Дж/моль; R — универсальная газовая постоянная, Дж/(моль·К);
    τ(T) — время достижения заданной доли при изотерме, с. Второе соотношение —
    правило аддитивности Шейля для переменной температуры.
    Источники: Avrami (1939); Scheil (1935).
    """
    return jmak_scheil.latex


@formula(r"f_m = 1 - \exp\!\left(-b\,(M_s - T)\right),\qquad T < M_s")
def koistinen_marburger() -> str:
    """Мартенситное превращение (Koistinen–Marburger).

    Обозначения и единицы: f_m — доля мартенсита; b — эмпирический коэффициент, 1/К;
    M_s — температура начала мартенситного превращения, К; T — текущая
    температура, К. Источник: Koistinen, Marburger (1959).
    """
    return koistinen_marburger.latex


@formula(r"Q_{\mathrm{lat}} = \rho\sum_{i} L_i\,\frac{\partial f_i}{\partial t}")
def latent_heat_source() -> str:
    """Объёмный источник тепла от фазовых превращений.

    Обозначения и единицы: Q_lat — объёмная мощность, Вт/м³; ρ — плотность, кг/м³;
    L_i — удельная теплота i-го превращения, Дж/кг (перлит ≈ 77 кДж/кг,
    мартенсит ≈ 26 кДж/кг); f_i — доля i-й фазы; t — время, с.
    Источник: баланс энергии при фазовых переходах.
    """
    return latent_heat_source.latex


@formula(
    r"\frac{\mathrm{d}}{\mathrm{d}t}\int_{V}\rho"
    r"\left[\int_{T_{\mathrm{ref}}}^{T} c_p(\theta)\,\mathrm{d}\theta\right]\mathrm{d}V"
    r" = -\int_{\partial V} h\,(T_s - T_\infty)\,\mathrm{d}A + \dot{Q}_{\mathrm{lat}}"
)
def energy_balance() -> str:
    """Глобальный энергобаланс заготовки.

    Обозначения и единицы: V — объём, м³; ∂V — поверхность, м²; T_ref — опорная
    температура, К; θ — переменная интегрирования, К; Q_lat — суммарная мощность
    латентного тепла, Вт. Левая часть — скорость изменения энтальпии, правая —
    отвод тепла с поверхности и внутреннее тепловыделение.
    Источник: интегральная форма закона сохранения энергии.
    """
    return energy_balance.latex


@formula(
    r"\min_{\Gamma\cup\{t=0\}} T \;\le\; T(\mathbf{x}, t) \;\le\; "
    r"\max_{\Gamma\cup\{t=0\}} T"
)
def maximum_principle() -> str:
    """Принцип максимума для уравнения теплопроводности.

    Обозначения и единицы: T — температура, К; Γ — граница области; t — время, с;
    x — пространственная координата. Без внутренних источников температура в любой
    момент не выходит за пределы начальных и граничных значений (физический
    контроль корректности решения).
    Источник: теория уравнений параболического типа (принцип максимума).
    """
    return maximum_principle.latex
