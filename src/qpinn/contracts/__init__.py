"""Контракты (Design by Contract): проверки, декораторы, ContractViolation."""

from __future__ import annotations

from .checks import (
    ContractViolation,
    check_checksums,
    check_checkpoint,
    check_cooling_rate,
    check_energy_balance,
    check_files_exist,
    check_maximum_principle,
    check_no_long_gaps,
    check_pde_residual,
    check_phase_fractions,
    check_pinn_input,
    check_sensor_mae,
    check_sensor_signal,
    check_storage_budget,
    check_temperature_range,
    check_unique_run_ids,
    compute_checksum,
)
from .decorators import invariant, postcondition, precondition

__all__ = [
    "ContractViolation",
    "check_temperature_range", "check_no_long_gaps", "check_cooling_rate", "check_sensor_signal",
    "check_energy_balance", "check_maximum_principle", "check_phase_fractions",
    "compute_checksum", "check_unique_run_ids", "check_files_exist", "check_checksums", "check_storage_budget",
    "check_pinn_input", "check_checkpoint", "check_pde_residual", "check_sensor_mae",
    "precondition", "postcondition", "invariant",
]
