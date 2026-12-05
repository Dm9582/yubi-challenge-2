"""Yield-curve primitives: Nelson-Siegel-Svensson and observed-tenor curves.

Rates are decimals (0.07 == 7%) and continuously compounded.  Continuous
compounding is used end-to-end because it makes curve + spread discounting
additive and guarantees a clean inverse between prices and yields.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np


class Curve(Protocol):
    def zero(self, tenor_years: float) -> float: ...

    def discount(self, tenor_years: float) -> float: ...


@dataclass(frozen=True)
class NSSCurve:
    """Nelson-Siegel-Svensson zero curve.

    ``y(t) = b0 + b1 * (1-exp(-t/tau1))/(t/tau1)
             + b2 * ((1-exp(-t/tau1))/(t/tau1) - exp(-t/tau1))
             + b3 * ((1-exp(-t/tau2))/(t/tau2) - exp(-t/tau2))``
    """

    b0: float
    b1: float
    b2: float
    b3: float
    tau1: float
    tau2: float

    def zero(self, tenor_years: float) -> float:
        t = max(float(tenor_years), 1e-8)
        x1 = t / self.tau1
        x2 = t / self.tau2
        f1 = (1.0 - np.exp(-x1)) / x1
        f2 = (1.0 - np.exp(-x2)) / x2
        return float(self.b0 + self.b1 * f1 + self.b2 * (f1 - np.exp(-x1)) + self.b3 * (f2 - np.exp(-x2)))

    def discount(self, tenor_years: float) -> float:
        t = max(float(tenor_years), 0.0)
        if t == 0.0:
            return 1.0
        return float(np.exp(-self.zero(t) * t))


@dataclass(frozen=True)
class PiecewiseCurve:
    """Linearly interpolated observed zero curve with flat extrapolation."""

    tenors: tuple[float, ...]
    rates: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.rates) or len(self.tenors) < 2:
            raise ValueError("piecewise curve needs at least two matched tenors/rates")
        if any(b <= a for a, b in zip(self.tenors, self.tenors[1:], strict=False)):
            raise ValueError("curve tenors must be strictly increasing")

    def zero(self, tenor_years: float) -> float:
        t = max(float(tenor_years), 0.0)
        return float(np.interp(t, self.tenors, self.rates))

    def discount(self, tenor_years: float) -> float:
        t = max(float(tenor_years), 0.0)
        if t == 0.0:
            return 1.0
        return float(np.exp(-self.zero(t) * t))


@dataclass
class ObservedCurveHistory:
    """Observed zero-rate curve history, using the latest available date.

    Real CSV feeds often contain a sparse set of tenors rather than NSS
    parameters.  We keep the observed tenors and interpolate linearly within
    the most recent curve on or before the requested date.
    """

    dates: tuple[date, ...]
    tenors: tuple[float, ...]
    rates: np.ndarray  # shape (n_dates, n_tenors)
    _ordinals: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(self.dates) != len(self.rates):
            raise ValueError("observed curve dates and rates must align")
        if len(self.dates) == 0 or len(self.tenors) < 2:
            raise ValueError("observed curve history needs dates and at least two tenors")
        order = np.argsort(np.array([d.toordinal() for d in self.dates]))
        self.dates = tuple(self.dates[i] for i in order)
        self.rates = np.asarray(self.rates, dtype=float)[order]
        self._ordinals = np.array([d.toordinal() for d in self.dates], dtype=float)

    def at(self, value: date) -> PiecewiseCurve:
        ordinal = float(value.toordinal())
        assert self._ordinals is not None
        right = int(np.searchsorted(self._ordinals, ordinal, side="right"))
        row_index = max(0, min(right - 1, len(self.dates) - 1))
        return PiecewiseCurve(self.tenors, tuple(float(x) for x in self.rates[row_index]))

    def latest(self) -> PiecewiseCurve:
        return PiecewiseCurve(self.tenors, tuple(float(x) for x in self.rates[-1]))


@dataclass
class CurveHistory:
    """Daily curve parameter history with linear interpolation in parameter space."""

    dates: tuple[date, ...]
    params: np.ndarray  # shape (n_dates, 6): b0,b1,b2,b3,tau1,tau2
    _ordinals: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(self.dates) != len(self.params):
            raise ValueError("curve history dates and params must align")
        if len(self.dates) == 0:
            raise ValueError("curve history cannot be empty")
        order = np.argsort(np.array([d.toordinal() for d in self.dates]))
        self.dates = tuple(self.dates[i] for i in order)
        self.params = np.asarray(self.params, dtype=float)[order]
        self._ordinals = np.array([d.toordinal() for d in self.dates], dtype=float)

    def at(self, value: date) -> NSSCurve:
        ordinal = float(value.toordinal())
        assert self._ordinals is not None
        if ordinal <= self._ordinals[0]:
            row = self.params[0]
        elif ordinal >= self._ordinals[-1]:
            row = self.params[-1]
        else:
            right = int(np.searchsorted(self._ordinals, ordinal, side="right"))
            left = right - 1
            span = self._ordinals[right] - self._ordinals[left]
            weight = 0.0 if span == 0 else (ordinal - self._ordinals[left]) / span
            row = self.params[left] * (1.0 - weight) + self.params[right] * weight
        return NSSCurve(*[float(x) for x in row])

    def latest(self) -> NSSCurve:
        return NSSCurve(*[float(x) for x in self.params[-1]])


def nss_zero(params: Sequence[float], tenors: np.ndarray) -> np.ndarray:
    """Vectorized NSS evaluation used by the synthetic generator and diagnostics."""

    b0, b1, b2, b3, tau1, tau2 = params
    t = np.maximum(np.asarray(tenors, dtype=float), 1e-8)
    x1 = t / tau1
    x2 = t / tau2
    f1 = (1.0 - np.exp(-x1)) / x1
    f2 = (1.0 - np.exp(-x2)) / x2
    return np.asarray(
        b0 + b1 * f1 + b2 * (f1 - np.exp(-x1)) + b3 * (f2 - np.exp(-x2)),
        dtype=float,
    )
