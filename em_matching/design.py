"""Fair fixed-grid and adaptive comparisons with fine-mesh verification."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import product

import numpy as np

from .geometry import Geometry
from .matching import ResidualModel, Target, worst_return_loss
from .simulation import FINAL_MESH_MM, SCREEN_MESH_MM, OpenEMS, SimulationError, Solve
from .touchstone import Network

DEFAULT_LENGTHS_MM = (9.0, 12.0, 15.0, 18.0, 21.0)
DEFAULT_WIDTHS_MM = (2.15, 2.65, 3.15, 3.65, 4.15)


def grid(lengths: tuple[float, ...], widths: tuple[float, ...]) -> list[Geometry]:
    if len(lengths) < 2 or len(widths) < 2:
        raise ValueError("Use at least two lengths and two widths")
    if len(set(lengths)) != len(lengths) or len(set(widths)) != len(widths):
        raise ValueError("The length and width grids must contain distinct values")
    return [Geometry(length, width) for length, width in product(sorted(lengths), sorted(widths))]


@dataclass
class Search:
    solver: OpenEMS
    target: Target
    attempts: list[dict] = field(default_factory=list)
    solves: list[Solve] = field(default_factory=list)
    selected: Solve | None = None

    def run(self, geometry: Geometry, phase: str, forecast_db: float | None = None):
        mesh = FINAL_MESH_MM if phase == "verification" else SCREEN_MESH_MM
        report = {"geometry": asdict(geometry), "phase": phase, "mesh_mm": mesh}
        if forecast_db is not None:
            report["predicted_return_loss_db"] = forecast_db
        try:
            result = self.solver.run(geometry, mesh)
        except SimulationError as error:
            report.update({"passed": False, "error": str(error)})
            return None, report
        loss = worst_return_loss(result.network, self.target)
        report.update(
            {
                "run_id": result.metadata["run_id"],
                "worst_return_loss_db": loss,
                "passed": loss >= self.target.return_loss_db,
                "max_singular_value": result.metadata["max_singular_value"],
                "max_reciprocity_error": result.metadata["max_reciprocity_error"],
            }
        )
        return result, report

    def record(self, result: Solve | None, report: dict) -> None:
        self.attempts.append(report)
        if result:
            self.solves.append(result)

    def verify(self, geometry: Geometry, coarse: dict) -> bool:
        result, report = self.run(geometry, "verification")
        if result:
            report["coarse_to_fine_change_db"] = (
                report["worst_return_loss_db"] - coarse["worst_return_loss_db"]
            )
        self.record(result, report)
        if report["passed"]:
            self.selected = result
            return True
        return False

    def summary(self) -> dict:
        return {
            "evaluation_count": len(self.attempts),
            "port_excitation_count": 2 * len(self.attempts),
            "accepted_touchstone_count": len(self.solves),
            "return_loss_target_met": self.selected is not None,
            "selected": self.attempts[-1] if self.selected else None,
            "attempts": self.attempts,
        }


def fixed_grid(
    solver: OpenEMS,
    target: Target,
    pool: list[Geometry],
    *,
    early_stop: bool = False,
    workers: int = 1,
) -> Search:
    search = Search(solver, target)
    candidates = []
    if early_stop:
        for geometry in pool:
            result, report = search.run(geometry, "fixed_grid")
            search.record(result, report)
            if report["passed"] and search.verify(geometry, report):
                break
        return search
    # Execute independently, but publish in the predetermined length-then-width order.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for geometry, (result, report) in zip(
            pool,
            executor.map(lambda item: search.run(item, "fixed_grid"), pool),
            strict=True,
        ):
            search.record(result, report)
            if report["passed"]:
                candidates.append((geometry, report))
    candidates.sort(key=lambda item: -item[1]["worst_return_loss_db"])
    for geometry, report in candidates:
        if search.verify(geometry, report):
            break
    return search


def maximin_indices(points: np.ndarray, count: int) -> list[int]:
    selected = [int(np.argmin(np.linalg.norm(points - 0.5, axis=1)))]
    nearest = np.linalg.norm(points - points[selected[0]], axis=1)
    for _ in range(count - 1):
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[index], axis=1))
    return selected


def adaptive(
    solver: OpenEMS,
    target: Target,
    pool: list[Geometry],
    budget: int = 16,
    warmup: int = 4,
) -> Search:
    if not 2 <= warmup < min(budget, len(pool)):
        raise ValueError("Use at least two warm-up evaluations and reserve budget for optimization")
    search = Search(solver, target)
    surrogate = ResidualModel(pool, solver.frequencies)
    warmup_indices = maximin_indices(surrogate.x, warmup)
    observed: dict[int, Network] = {}
    coarse: dict[int, dict] = {}
    tried_fine = set()

    def probe(index: int, phase: str, forecast: float | None = None) -> None:
        result, notes = search.run(pool[index], phase, forecast)
        search.record(result, notes)
        coarse[index] = notes
        if result:
            observed[index] = result.network

    for idx in warmup_indices:
        probe(idx, "warmup")
    while len(search.attempts) < budget:
        rank, forecasts = surrogate.rank(target, observed)
        for index in rank:
            if index in tried_fine:
                continue
            if index in coarse:
                if not coarse[index]["passed"]:
                    continue
                tried_fine.add(index)
                if search.verify(pool[index], coarse[index]):
                    return search
                break
            if len(search.attempts) < budget - 1:
                probe(index, "surrogate", float(forecasts[index]))
                if coarse[index]["passed"]:
                    tried_fine.add(index)
                    if search.verify(pool[index], coarse[index]):
                        return search
                break
        else:
            break
    return search


def compare(
    solver: OpenEMS,
    target: Target,
    pool: list[Geometry],
    *,
    budget: int,
    warmup: int,
    workers: int,
) -> tuple[dict, Search, Search, Search]:
    target.band(solver.frequencies)
    # Adaptive runs first and sees only its own completed screening evaluations.
    proposed = adaptive(solver, target, pool, budget=budget, warmup=warmup)
    baseline = fixed_grid(solver, target, pool, workers=workers)
    early = fixed_grid(solver, target, pool, early_stop=True)

    def reduction(reference: Search) -> float | None:
        if proposed.selected is None or reference.selected is None:
            return None
        return 100 * (1 - len(proposed.attempts) / len(reference.attempts))

    savings = reduction(baseline)
    report = {
        "backend": solver.backend,
        "target": asdict(target),
        "grid": [asdict(geometry) for geometry in pool],
        "frequency_hz": solver.frequencies.tolist(),
        "budget": budget,
        "warmup": warmup,
        "evaluation_definition": "One geometry at one mesh with two independent port excitations",
        "fixed_grid": baseline.summary(),
        "early_stop_grid": early.summary(),
        "surrogate": proposed.summary(),
        "evaluation_reduction_pct": savings,
        "early_stop_evaluation_reduction_pct": reduction(early),
        "resume_target_reduction_pct": 35,
        "numerical_threshold_met": savings is not None and savings >= 35,
    }
    return report, proposed, baseline, early
