"""Физика quenching-pinn: свойства, кинетика, теплоотдача, конфигурация."""

from __future__ import annotations

from . import htc, kinetics, properties
from .config import (
    HTCParams,
    MaterialProperties,
    Scenario,
    Sensor,
    celsius_to_kelvin,
    kelvin_to_celsius,
    load_htc,
    load_material,
    load_scenarios,
    project_root,
)

__all__ = [
    "htc",
    "kinetics",
    "properties",
    "HTCParams",
    "MaterialProperties",
    "Scenario",
    "Sensor",
    "celsius_to_kelvin",
    "kelvin_to_celsius",
    "load_htc",
    "load_material",
    "load_scenarios",
    "project_root",
]

