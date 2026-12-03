from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from em_matching.design import adaptive, compare, grid
from em_matching.geometry import Geometry
from em_matching.matching import ResidualModel, Target, prior
from em_matching.simulation import DEFAULT_FREQUENCY_HZ, FINAL_MESH_MM, SimulationError, Solve
from em_matching.touchstone import Network


def test_candidate_grid_is_independent_of_argument_order():
    assert grid([15, 9], [3.15, 2.8]) == [
        Geometry(9, 2.8),
        Geometry(9, 3.15),
        Geometry(15, 2.8),
        Geometry(15, 3.15),
    ]
    with pytest.raises(ValueError, match="distinct"):
        grid([9, 9], [2.8, 3.15])


def test_gp_updates_complex_response_and_uncertainty():
    pool = grid([9, 12, 15], [2.15, 2.8, 3.65])
    frequency = DEFAULT_FREQUENCY_HZ
    model = ResidualModel(pool, frequency)
    index = 4
    predicted = prior(pool[index], frequency)
    measured = predicted * (0.92 + 0.05j)
    fits, std = model.predict({index: Network(frequency, measured)})
    assert np.max(np.abs(fits[index] - measured)) < 1e-4
    assert std[index] < std[0]
    ranked, loss = model.rank(Target(), {index: Network(frequency, measured)})
    assert sorted(ranked) == list(range(len(pool)))
    assert np.isfinite(loss).all()


class NetworkFixture:
    backend = {"solver": "test-fixture"}
    frequencies = DEFAULT_FREQUENCY_HZ

    def __init__(self, failure=False):
        self.calls = []
        self.failure = failure

    def run(self, geometry, mesh_mm):
        self.calls.append((geometry, mesh_mm))
        if self.failure and geometry == Geometry(12, 2.8):
            raise SimulationError("Fixture failure")
        magnitude = 0.25
        if geometry.length_mm == 9 and geometry.width_mm in [2.8, 3.65]:
            magnitude = 0.08
        if geometry == Geometry(9, 3.65) and mesh_mm == FINAL_MESH_MM:
            magnitude = 0.21
        data = np.zeros((len(self.frequencies), 2, 2), dtype=complex)
        data[:, 0, 0] = magnitude
        return Solve(
            Network(self.frequencies, data),
            Path("unused"),
            {
                "run_id": f"{geometry}/{mesh_mm}",
                "max_singular_value": magnitude,
                "max_reciprocity_error": 0,
                "request": {"geometry": asdict(geometry), "mesh_mm": mesh_mm},
            },
        )


def test_attempt_counts_include_failures_and_fine_mesh():
    pool = grid([9, 12, 15], [2.15, 2.8, 3.65])
    solver = NetworkFixture(failure=True)
    report, proposed, fixed, early = compare(
        solver,
        Target(load_r_ohm=50),
        pool,
        budget=12,
        warmup=2,
        workers=2,
    )
    for search in (proposed, fixed, early):
        assert search.selected is not None
        assert search.attempts[-1]["phase"] == "verification"
        assert search.attempts[-1]["geometry"] == asdict(Geometry(9, 2.8))
    assert report["fixed_grid"]["evaluation_count"] == len(pool) + 1
    assert report["fixed_grid"]["accepted_touchstone_count"] == len(pool)
    assert report["early_stop_grid"]["evaluation_count"] == 3
    assert report["surrogate"]["evaluation_count"] <= 12
    assert report["surrogate"]["port_excitation_count"] == 2 * len(proposed.attempts)


def test_unreachable_target_respects_budget():
    pool = grid([9, 12, 15], [2.15, 2.65, 3.15])
    search = adaptive(NetworkFixture(), Target(return_loss_db=80), pool, budget=5, warmup=2)
    assert search.selected is None
    assert len(search.attempts) <= 5
    assert all(attempt["phase"] != "verification" for attempt in search.attempts)
