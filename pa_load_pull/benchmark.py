"""Compare load selection on a shared pool of simulator-scored candidates."""

import platform
from collections.abc import Callable
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import qmc

from .dataset import Simulator, evaluate, load
from .search import constraint_mask, load_points, rank_loads
from .surrogate import Surrogate, with_output_power
from .sweep import INPUTS, TARGETS, in_domain

METHODS = ("surrogate", "interpolation", "direct")
INTERPOLATION_NEIGHBORS = 8
Limits = tuple[float | None, float | None]


class Interpolation:
    """Inverse-square distance weighting on the training points only."""

    def __init__(self, x: np.ndarray, y: np.ndarray, domain: dict):
        limits = np.asarray([domain[key] for key in INPUTS[:3]])
        self.scale = np.r_[np.ptp(limits, axis=1), [domain["gamma_max"]] * 2]
        self.tree = cKDTree(x / self.scale)
        self.values = y[:, :2]
        self.neighbors = min(len(x), INTERPOLATION_NEIGHBORS)

    def predict(self, points: np.ndarray) -> np.ndarray:
        distance, index = self.tree.query(points / self.scale, k=range(1, self.neighbors + 1))
        weights = (np.maximum(distance[:, :1], 1e-12) / np.maximum(distance, 1e-12)) ** 2
        predictions = (self.values[index] * weights[..., None]).sum(axis=1) / weights.sum(
            axis=1, keepdims=True
        )
        return with_output_power(predictions, points)


def default_cases(domain: dict, compact: bool = False) -> list[tuple[float, ...]]:
    fractions = ([0.03, 0.65, 0.97], [21 / 27, 24 / 27, 1.0], [0.05, 0.625, 0.95])
    axes = [
        np.interp(coords, [0, 1], domain[name])
        for name, coords in zip(INPUTS[:3], fractions, strict=True)
    ]
    return list(product(axes[0], axes[1][1:2], axes[2][1:2])) if compact else list(product(*axes))


def metrics(predictions: np.ndarray, values: np.ndarray) -> dict:
    error = np.abs(predictions - values)
    if not len(error):
        return {"mae": None, "p95_absolute_error": None}
    return {
        "mae": dict(zip(TARGETS, error.mean(axis=0).tolist(), strict=True)),
        "p95_absolute_error": dict(
            zip(TARGETS, np.quantile(error, 0.95, axis=0).tolist(), strict=True)
        ),
    }


def off_grid(
    model: Surrogate, interpolation: Interpolation, simulator: Simulator, power: int
) -> dict:
    domain = model.metadata["domain"]
    samples = qmc.Sobol(d=5, scramble=True, seed=11).random_base2(power)
    bounds = np.asarray([domain[key] for key in INPUTS[:3]])
    operating = bounds[:, 0] + samples[:, :3] * np.ptp(bounds, axis=1)
    gamma = domain["gamma_max"] * np.sqrt(samples[:, 3]) * np.exp(2j * np.pi * samples[:, 4])
    points = np.column_stack((operating, gamma.real, gamma.imag))
    values, _, errors = evaluate(simulator, points)
    good = np.asarray([not error for error in errors])
    points, values = points[good], values[good]
    prediction, _, interval = model.predict(points)
    return {
        "attempted_points": len(points),
        "converged_points": int(good.sum()),
        "surrogate": {
            **metrics(prediction, values),
            "interval_coverage": dict(
                zip(
                    TARGETS,
                    (np.abs(prediction - values) <= interval).mean(axis=0).tolist(),
                    strict=True,
                )
            )
            if good.any()
            else None,
        },
        "interpolation": metrics(interpolation.predict(points), values),
    }


def selected_load(point: np.ndarray, values: np.ndarray) -> dict:
    return {
        "point": dict(zip(INPUTS, point.tolist(), strict=True)),
        "simulation": dict(zip(TARGETS, values.tolist(), strict=True)),
    }


def verify_ranked(simulator: Simulator, ranked: np.ndarray, limits: Limits) -> dict:
    attempts = failed = violations = 0
    selected = None
    for point in ranked:
        values, _, errors = evaluate(simulator, point[None, :])
        attempts += 1
        if errors[0]:
            failed += 1
        elif constraint_mask(values, *limits)[0]:
            selected = selected_load(point, values[0])
            break
        else:
            violations += 1
    return {
        "selected": selected,
        "simulator_points": attempts,
        "backend_calls": attempts,
        "failed_points": failed,
        "constraint_violations": violations,
    }


def direct_search(simulator: Simulator, points: np.ndarray, limits: Limits) -> dict:
    values, _, errors = evaluate(simulator, points)
    feasible = np.flatnonzero(constraint_mask(values, *limits))
    best = feasible[np.argmax(values[feasible, 1])] if len(feasible) else None
    failed = sum(bool(error) for error in errors)
    return {
        "selected": selected_load(points[best], values[best]) if best is not None else None,
        "simulator_points": len(points),
        "backend_calls": 1,
        "failed_points": failed,
        "constraint_violations": len(points) - len(feasible) - failed,
    }


def score_case(
    model: Surrogate,
    interpolation: Interpolation,
    backends: dict[str, Simulator],
    case: tuple[float, ...],
    pool_power: int,
    budget: int,
    limits: Limits,
) -> dict:
    points = load_points(case, model.metadata["domain"]["gamma_max"], pool_power)
    start = perf_counter()
    candidates = rank_loads(model, points, budget, "pae_pct", 1.5, *limits)
    ranked = np.asarray([[candidate["point"][key] for key in INPUTS] for candidate in candidates])
    surrogate = verify_ranked(backends["surrogate"], ranked, limits)
    surrogate["elapsed_ms"] = 1000 * (perf_counter() - start)

    start = perf_counter()
    prediction = interpolation.predict(points)
    feasible = np.flatnonzero(constraint_mask(prediction, *limits))
    order = feasible[np.argsort(-prediction[feasible, 1], kind="stable")[:budget]]
    baseline = verify_ranked(backends["interpolation"], points[order], limits)
    baseline["elapsed_ms"] = 1000 * (perf_counter() - start)

    start = perf_counter()
    reference = direct_search(backends["direct"], points, limits)
    reference["elapsed_ms"] = 1000 * (perf_counter() - start)
    for result in (surrogate, baseline):
        best, chosen = reference["selected"], result["selected"]
        result["pae_gap_pp"] = (
            best["simulation"]["pae_pct"] - chosen["simulation"]["pae_pct"]
            if best and chosen and not reference["failed_points"]
            else None
        )
    return {
        "operating_point": dict(zip(INPUTS[:3], case, strict=True)),
        "surrogate": surrogate,
        "interpolation": baseline,
        "direct": reference,
    }


def summarize(cases: list[dict]) -> dict:
    summary = {}
    for method in METHODS:
        results = [case[method] for case in cases]
        verified = [result for result in results if result["selected"]]
        times = [result["elapsed_ms"] for result in results]
        verified_times = [result["elapsed_ms"] for result in verified]
        gaps = [r["pae_gap_pp"] for r in verified if r.get("pae_gap_pp") is not None]
        summary[method] = {
            "verified_cases": len(verified),
            "missed_reference_feasible_cases": sum(
                bool(case["direct"]["selected"]) and not case[method]["selected"] for case in cases
            ),
            **{
                key: sum(result[key] for result in results)
                for key in (
                    "simulator_points",
                    "backend_calls",
                    "failed_points",
                    "constraint_violations",
                )
            },
            "median_case_ms": float(np.median(times)),
            "median_verified_case_ms": float(np.median(verified_times)) if verified else None,
            "p95_verified_case_ms": float(np.quantile(verified_times, 0.95)) if verified else None,
            "mean_pae_gap_pp": float(np.mean(gaps)) if gaps else None,
            "max_pae_gap_pp": max(gaps) if gaps else None,
        }
    return summary


def benchmark(
    model: Surrogate,
    dataset: Path,
    simulator: Callable[[str], Simulator],
    cases: list[tuple[float, ...]],
    *,
    off_grid_power: int,
    pool_power: int,
    budget: int,
    min_output_power_dbm: float,
    min_gain_db: float | None,
) -> dict:
    if not 1 <= off_grid_power <= 14 or not 1 <= pool_power <= 12 or not 1 <= budget <= 32:
        raise ValueError("Use off-grid power 1–14, pool power 1–12 and verification budget 1–32")
    limits = (min_output_power_dbm, min_gain_db)
    if not all(np.isfinite(value) for value in limits if value is not None):
        raise ValueError("Constraints must be finite")
    domain = model.metadata["domain"]
    if (
        not cases
        or any(len(case) != 3 or not in_domain([*case, 0, 0], domain)[0] for case in cases)
        or len(set(cases)) != len(cases)
    ):
        raise ValueError(
            "Provide distinct three-value operating conditions within the model domain"
        )
    x, y, split, meta = load(dataset)
    if meta["dataset_id"] != model.metadata["dataset_id"]:
        raise ValueError("The model and benchmark dataset must have the same dataset ID")
    training = split == 0
    if not training.any():
        raise ValueError("Interpolation needs converged training rows")
    backends = {method: simulator(method) for method in ("off_grid", *METHODS)}
    if any(backend.provenance != model.metadata["provenance"] for backend in backends.values()):
        raise ValueError("The benchmark simulator must match the model's training provenance")
    interpolation = Interpolation(x[training], y[training], domain)
    accuracy = off_grid(model, interpolation, backends["off_grid"], off_grid_power)
    results = [
        score_case(model, interpolation, backends, case, pool_power, budget, limits)
        for case in cases
    ]
    return {
        "dataset_id": meta["dataset_id"],
        "provenance": model.metadata["provenance"],
        "training": model.metadata["training"],
        "environment": {
            "os": platform.system(),
            "architecture": platform.machine(),
            "torch_threads": torch.get_num_threads(),
        },
        "protocol": {
            "objective": "pae_pct",
            "min_output_power_dbm": min_output_power_dbm,
            "min_gain_db": min_gain_db,
            "load_pool_size": 2**pool_power + 1,
            "maximum_candidate_verifications": budget,
            "case_count": len(cases),
            "off_grid_seed": 11,
            "load_pool_seed": 42,
            "interpolation_neighbors": interpolation.neighbors,
        },
        "off_grid_accuracy": accuracy,
        "search_summary": summarize(results),
        "cases": results,
    }
