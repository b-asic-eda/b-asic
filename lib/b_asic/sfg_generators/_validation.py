"""Shared argument checks for signal flow graph generators."""

from math import isfinite
from numbers import Real


def _positive_int(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 1:
        raise ValueError(f"{label} must be positive")


def _validate_points(points: int) -> None:
    _positive_int(points, "points")
    if points & (points - 1):
        raise ValueError("points must be a power of two")


def _finite_real(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number")
    if not isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _validate_choice(
    value: str | None, label: str, choices: tuple[str | None, ...]
) -> None:
    """Distinguish a wrong option type from an unknown option value."""
    if value is None and None in choices:
        return
    if not isinstance(value, str):
        expected = "a string or None" if None in choices else "a string"
        raise TypeError(f"{label} must be {expected}")
    if value not in choices:
        raise ValueError(f"{label} must be one of {choices}")


def _validate_data_type(data_type: str) -> None:
    _validate_choice(data_type, "data_type", ("real", "complex", "split"))


def _validate_pe(pe: str | None, *, allow_givens: bool = False) -> None:
    choices = (
        ("addsub", "mads", "givens", None) if allow_givens else ("addsub", "mads", None)
    )
    _validate_choice(pe, "pe", choices)
