"""Декораторы контрактов: предусловия, постусловия, инварианты."""

from __future__ import annotations

from functools import wraps
from typing import Callable


def precondition(check: Callable) -> Callable:
    """Выполнить check(*args, **kwargs) до функции (бросает ContractViolation)."""

    def deco(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            check(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper

    return deco


def postcondition(check: Callable) -> Callable:
    """Выполнить check(result, *args, **kwargs) после функции."""

    def deco(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            check(result, *args, **kwargs)
            return result

        return wrapper

    return deco


def invariant(check: Callable) -> Callable:
    """Инвариант объекта: check(self) до и после метода."""

    def deco(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            check(self)
            result = func(self, *args, **kwargs)
            check(self)
            return result

        return wrapper

    return deco
