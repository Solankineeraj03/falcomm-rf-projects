"""Sweep definitions, operating-point units, and load-region partitions."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from json import dumps, loads
from pathlib import Path

import numpy as np

INPUTS = ("frequency_ghz", "input_power_dbm", "supply_v", "gamma_real", "gamma_imag")
TARGETS = ("gain_db", "pae_pct", "output_power_dbm")
SPLITS = ("train", "validation", "calibration", "test")
Z0_OHM = 50.0


def fingerprint(value: object) -> str:
    return sha256(dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def dbm_to_w(dbm):
    return 10 ** ((np.asarray(dbm) - 30.0) / 10.0)


def w_to_dbm(watts):
    return 10 * np.log10(watts) + 30.0


def impedance(gamma):
    return Z0_OHM * (1 + gamma) / (1 - gamma)


@dataclass(frozen=True)
class Sweep:
    frequency_ghz: tuple[float, ...] = (1.8, 2.0, 2.2, 2.4, 2.6, 2.8)
    input_power_dbm: tuple[float, ...] = (-14, -11, -8, -5, -2, 1, 4, 7, 10, 13)
    supply_v: tuple[float, ...] = (3, 3.5, 4, 4.5, 5)
    load_radii: tuple[float, ...] = (0.13, 0.29, 0.45, 0.61, 0.77)
    phase_count: int = 12
    validation_sectors: tuple[int, ...] = (1,)
    calibration_sectors: tuple[int, ...] = (6,)
    test_sectors: tuple[int, ...] = (3, 9)

    def __post_init__(self):
        for key in (*INPUTS[:3], "load_radii"):
            values = tuple(getattr(self, key))
            object.__setattr__(self, key, values)
            if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
                raise ValueError(f"{key} must have at least two increasing finite values")
        if self.frequency_ghz[0] <= 0 or self.supply_v[0] <= 0:
            raise ValueError("Frequency and supply must be positive")
        if not 0 < self.load_radii[0] < self.load_radii[-1] < 1:
            raise ValueError("Reflection magnitudes must be between zero and one")
        if type(self.phase_count) is not int or not 4 <= self.phase_count <= 360:
            raise ValueError("Use 4 to 360 phase sectors")
        sectors = []
        for name in SPLITS[1:]:
            key = f"{name}_sectors"
            group = tuple(getattr(self, key))
            object.__setattr__(self, key, group)
            if not group or any(type(i) is not int or not 0 <= i < self.phase_count for i in group):
                raise ValueError(f"Invalid {key}")
            sectors.extend(group)
        if len(set(sectors)) != len(sectors) or len(sectors) >= self.phase_count:
            raise ValueError(
                "Validation, calibration and test sectors must leave disjoint training data"
            )

    @classmethod
    def read(cls, path: Path | None) -> "Sweep":
        return cls(**loads(path.read_text(encoding="utf-8"))) if path else cls()

    @property
    def domain(self) -> dict:
        return {
            **{key: [getattr(self, key)[0], getattr(self, key)[-1]] for key in INPUTS[:3]},
            "gamma_max": self.load_radii[-1],
            "reference_ohm": Z0_OHM,
        }

    def points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        by_sector = np.zeros(self.phase_count, dtype=np.uint8)
        for idx, name in enumerate(SPLITS[1:], 1):
            by_sector[list(getattr(self, f"{name}_sectors"))] = idx
        points, sectors = [], []
        for frequency, drive, supply, radius, sector in product(
            self.frequency_ghz,
            self.input_power_dbm,
            self.supply_v,
            self.load_radii,
            range(self.phase_count),
        ):
            gamma = radius * np.exp(2j * np.pi * sector / self.phase_count)
            points.append((frequency, drive, supply, gamma.real, gamma.imag))
            sectors.append(sector)
        sectors = np.asarray(sectors, dtype=np.uint16)
        return np.asarray(points), sectors, by_sector[sectors]


def sweep_id(spec: Sweep, provenance: dict) -> str:
    return fingerprint({"sweep": asdict(spec), "backend": provenance, "schema": 1})


def in_domain(points: np.ndarray, domain: dict) -> np.ndarray:
    points = np.atleast_2d(points)
    limits = np.array([domain[key] for key in INPUTS[:3]])
    return (
        np.isfinite(points).all(axis=1)
        & (points[:, :3] >= limits[:, 0]).all(axis=1)
        & (points[:, :3] <= limits[:, 1]).all(axis=1)
        & (np.hypot(points[:, 3], points[:, 4]) <= domain["gamma_max"] + 1e-12)
    )
