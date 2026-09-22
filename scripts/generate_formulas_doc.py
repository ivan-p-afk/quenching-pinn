"""Генерация docs/physics_formulas.md из реестра формул.

Запуск: python scripts/generate_formulas_doc.py
Изменение физики — синхронно в src/qpinn/registry/formulas.py и
docs/physics_formulas.md (правило проекта); скрипт обеспечивает синхронизацию.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from qpinn.registry.formulas import FORMULAS  # noqa: E402

_TITLES = {
    "heat_equation_1d": "Уравнение теплопроводности (1D)",
    "heat_equation_2d_axisym": "Уравнение теплопроводности (2D, осесимметрия)",
    "boundary_condition_boiling": "Граничное условие (режимы кипения)",
    "initial_condition": "Начальное условие",
    "jmak_scheil": "Диффузионное превращение (JMAK + Шейль)",
    "koistinen_marburger": "Мартенсит (Koistinen–Marburger)",
    "latent_heat_source": "Источник латентного тепла",
    "energy_balance": "Энергобаланс",
    "maximum_principle": "Принцип максимума",
}


def build_markdown() -> str:
    """Собрать Markdown-текст со всеми формулами реестра."""
    lines = [
        "# Формулы физики quenching-pinn",
        "",
        "Файл сгенерирован из `src/qpinn/registry/formulas.py` "
        "скриптом `scripts/generate_formulas_doc.py`.",
        "Единицы: внутри расчёта температура в К; в данных и на графиках — °C.",
        "",
    ]
    for name, fn in FORMULAS.items():
        title = _TITLES.get(name, name)
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"Идентификатор: `{name}`.")
        lines.append("")
        lines.append("$$")
        lines.append(fn.latex)
        lines.append("$$")
        lines.append("")
        doc = (fn.__doc__ or "").strip()
        if doc:
            lines.append(doc)
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Записать docs/physics_formulas.md и вывести число формул."""
    out = _ROOT / "docs" / "physics_formulas.md"
    out.write_text(build_markdown(), encoding="utf-8")
    print(f"Записано {out} ({len(FORMULAS)} формул)")


if __name__ == "__main__":
    main()
