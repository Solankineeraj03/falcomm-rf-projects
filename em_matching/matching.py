"""Transmission-line prior, loaded return loss, and an EM residual surrogate."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from .geometry import (
    C0,
    FEED_MM,
    FEED_WIDTH_MM,
    LOSS_TANGENT,
    PROBE_SHIFT_MM,
    Z0_OHM,
    Geometry,
    microstrip,
)
from .touchstone import Network


@dataclass(frozen=True)
class Target:
    low_ghz: float = 2.34
    high_ghz: float = 2.54
    return_loss_db: float = 18.0
    load_r_ohm: float = 25.0
    load_x_ohm: float = 0.0

    def __post_init__(self):
        for value in (
            self.low_ghz,
            self.high_ghz,
            self.return_loss_db,
            self.load_r_ohm,
            self.load_x_ohm,
        ):
            if not isfinite(value):
                raise ValueError("Target values must be finite")
        if not 0 < self.low_ghz < self.high_ghz or self.return_loss_db <= 0 or self.load_r_ohm <= 0:
            raise ValueError(
                "Use an increasing positive band, positive return loss and a passive load"
            )

    def band(self, frequency_hz: np.ndarray) -> np.ndarray:
        start, end = self.low_ghz * 1e9, self.high_ghz * 1e9
        if start < frequency_hz[0] or end > frequency_hz[-1]:
            raise ValueError("Target band falls outside the simulation frequency grid")
        return np.r_[start, frequency_hz[(frequency_hz > start) & (frequency_hz < end)], end]


def loaded_reflection(s: np.ndarray, target: Target, z0_ohm: float = Z0_OHM) -> np.ndarray:
    load = complex(target.load_r_ohm, target.load_x_ohm)
    gamma = (load - z0_ohm) / (load + z0_ohm)
    return s[..., 0, 0] + s[..., 0, 1] * s[..., 1, 0] * gamma / (1 - s[..., 1, 1] * gamma)


def return_loss(reflection: np.ndarray) -> np.ndarray:
    return -20 * np.log10(np.maximum(np.abs(reflection), 1e-12))


def worst_return_loss(network: Network, target: Target) -> float:
    band = target.band(network.frequency_hz)
    reflection = loaded_reflection(network.s, target, network.z0_ohm[1])
    in_band = np.interp(band, network.frequency_hz, reflection)
    return float(return_loss(in_band).min())


def line(frequencies: np.ndarray, width_mm: float, length_mm: float) -> np.ndarray:
    z, epsilon = microstrip(width_mm)
    phase = 2 * np.pi * frequencies * np.sqrt(epsilon) / C0 * length_mm * 1e-3
    propagation = (LOSS_TANGENT / 2 + 1j) * phase
    diagonal = np.cosh(propagation)
    off_diagonal = np.sinh(propagation)
    return np.stack([diagonal, z * off_diagonal, off_diagonal / z, diagonal], axis=-1).reshape(
        -1, 2, 2
    )


def prior(geometry: Geometry, frequencies: np.ndarray) -> np.ndarray:
    feed = line(frequencies, FEED_WIDTH_MM, FEED_MM - PROBE_SHIFT_MM)
    transformer = line(frequencies, geometry.width_mm, geometry.length_mm)
    abcd = feed @ transformer @ feed
    a, b, c, d = abcd.reshape(-1, 4).T
    denominator = a + b / Z0_OHM + c * Z0_OHM + d
    return np.stack(
        [
            (a + b / Z0_OHM - c * Z0_OHM - d) / denominator,
            2 / denominator,
            2 / denominator,
            (-a + b / Z0_OHM - c * Z0_OHM + d) / denominator,
        ],
        axis=-1,
    ).reshape(-1, 2, 2)


class ResidualModel:
    """A Gaussian process learns the complex difference from the circuit prior."""

    def __init__(self, pool: list[Geometry], frequencies: np.ndarray):
        self.pool = pool
        self.frequencies = frequencies
        axes = np.array([(g.length_mm, g.width_mm) for g in pool])
        self.x = (axes - axes.min(axis=0)) / np.maximum(np.ptp(axes, axis=0), 1e-9)
        self.prior = np.stack([prior(g, frequencies) for g in pool])

    def predict(self, observed: dict[int, Network]) -> tuple[np.ndarray, np.ndarray]:
        indices = list(observed)
        if not indices:
            return self.prior, np.zeros(len(self.pool))
        true = np.stack([observed[index].s for index in indices])
        residual = (true - self.prior[indices]).reshape(len(indices), -1)
        combined = np.column_stack((residual.real, residual.imag))
        model = GaussianProcessRegressor(
            kernel=Matern(length_scale=0.6, nu=2.5, length_scale_bounds="fixed"),
            normalize_y=False,
            alpha=5e-4,
            optimizer=None,
        ).fit(self.x[indices], combined)
        delta, uncertainty = model.predict(self.x, return_std=True)
        re, im = np.hsplit(delta, 2)
        corrected = self.prior + (re + 1j * im).reshape(self.prior.shape)
        # Scale the shared kernel variance in units of the observed complex correction.
        correction_scale = np.sqrt(np.mean(np.abs(residual) ** 2))
        return corrected, uncertainty.mean(axis=1) * max(0.01, correction_scale)

    def rank(self, target: Target, observed: dict[int, Network]) -> tuple[np.ndarray, np.ndarray]:
        predictions, uncertainty = self.predict(observed)
        band = target.band(self.frequencies)
        response = loaded_reflection(predictions, target)
        absolute = np.array(
            [np.abs(np.interp(band, self.frequencies, reflection)).max() for reflection in response]
        )
        best_plausible = np.maximum(absolute - 0.75 * uncertainty, 0.01)
        return np.argsort(best_plausible, kind="stable"), return_loss(absolute)
