"""Uncertainty-guided load candidates and independent simulator verification."""

import numpy as np
from scipy.stats import qmc

from .dataset import Simulator, evaluate
from .surrogate import Surrogate
from .sweep import INPUTS, TARGETS, impedance, in_domain


def recommendation(
    model: Surrogate,
    frequency_ghz: float,
    input_power_dbm: float,
    supply_v: float,
    *,
    count: int = 8,
    objective: str = "pae_pct",
    beta: float = 1.5,
    min_output_power_dbm: float | None = None,
    min_gain_db: float | None = None,
) -> list[dict]:
    if not 1 <= count <= 32 or not np.isfinite(beta) or not 0 <= beta <= 10:
        raise ValueError("Use 1–32 candidates and an uncertainty weight between 0 and 10")
    if objective not in TARGETS:
        raise ValueError("Unknown objective")
    domain = model.metadata["domain"]
    operating_point = [frequency_ghz, input_power_dbm, supply_v]
    if not in_domain([*operating_point, 0, 0], domain)[0]:
        raise ValueError("Operating point is outside the trained sweep domain")
    disk = qmc.Sobol(d=2, scramble=True, seed=42).random_base2(m=11)
    radius = domain["gamma_max"] * np.sqrt(disk[:, 0])
    gamma = np.r_[0j, radius * np.exp(2j * np.pi * disk[:, 1])]
    points = np.column_stack((np.tile(operating_point, (len(gamma), 1)), gamma.real, gamma.imag))
    means, spread, margin = model.predict(points)
    feasible = np.ones(len(points), dtype=bool)
    for index, constraint in [(0, min_gain_db), (2, min_output_power_dbm)]:
        if constraint is not None:
            feasible &= means[:, index] - margin[:, index] >= constraint
    channel = TARGETS.index(objective)
    scores = means[:, channel] + beta * spread[:, channel]
    used = []
    candidates = []
    for index in np.argsort(-scores, kind="stable"):
        if not feasible[index] or any(abs(gamma[index] - gamma[i]) < 0.055 for i in used):
            continue
        used.append(index)
        load = impedance(gamma[index])
        candidates.append(
            {
                "rank": len(used),
                "point": dict(zip(INPUTS, points[index].tolist(), strict=True)),
                "load_r_ohm": float(load.real),
                "load_x_ohm": float(load.imag),
                "predicted": dict(zip(TARGETS, means[index].tolist(), strict=True)),
                "ensemble_std": dict(zip(TARGETS, spread[index].tolist(), strict=True)),
                "interval_half_width": dict(zip(TARGETS, margin[index].tolist(), strict=True)),
                "acquisition_score": float(scores[index]),
            }
        )
        if len(used) == count:
            break
    return candidates


def verify(model: Surrogate, simulator: Simulator, candidates: list[dict]) -> list[dict]:
    if model.metadata["provenance"] != simulator.provenance:
        raise ValueError("Verification simulator must match the model's training provenance")
    if not candidates:
        return []
    points = np.asarray([[candidate["point"][name] for name in INPUTS] for candidate in candidates])
    if not in_domain(points, model.metadata["domain"]).all():
        raise ValueError("Candidate lies outside the trained sweep domain")
    values, dc_power, errors = evaluate(simulator, points)
    return [
        {
            **candidate,
            "converged": not error,
            "simulation": dict(zip(TARGETS, row.tolist(), strict=True)) if not error else None,
            "dc_power_w": float(pdc) if not error else None,
            "error": error or None,
        }
        for candidate, row, pdc, error in zip(candidates, values, dc_power, errors, strict=True)
    ]
