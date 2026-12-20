"""Replay actual EM design search and fine-verification using both archived meshes.

Each target starts without observed geometries. All guided policies have the same
16-evaluation budget, including verification. All data come from validated
Touchstone solves. Reconstructed solver work is distinct from measured wall time.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from em_matching.design import Search, adaptive
from em_matching.geometry import Geometry
from em_matching.matching import ResidualModel, Target, worst_return_loss
from em_matching.simulation import FINAL_MESH_MM, SCREEN_MESH_MM, Solve
from em_matching.touchstone import Network, read_touchstone

from .em_cost_and_retargeting import load_coarse, original_cost
from .paths import ARCHIVE, ROOT, WORK

BUDGET = 16


class ReplaySolver:
    def __init__(self, frequencies, solutions):
        self.frequencies = frequencies
        self.solutions = solutions

    def run(self, geometry, mesh_mm=SCREEN_MESH_MM):
        return self.solutions[(geometry, mesh_mm)]


def ordered_search(solver, target, pool, order):
    search = Search(solver, target)
    for index in order:
        if len(search.attempts) >= BUDGET:
            break
        geometry = pool[index]
        solved, note = search.run(geometry, "fixed_grid")
        search.record(solved, note)
        if note["passed"] and len(search.attempts) < BUDGET and search.verify(geometry, note):
            break
    return search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ARCHIVE)
    parser.add_argument("--coarse-cache", type=Path, default=WORK / "coarse")
    parser.add_argument("--fine-cache", type=Path, default=WORK / "fine")
    parser.add_argument("--output", type=Path, default=WORK / "em_verified_replay.json")
    args = parser.parse_args()
    source = json.loads((ROOT / "em_matching/results/benchmark.json").read_text())
    retarget = json.loads((args.inputs / "em_cost_and_retargeting.json").read_text())[
        "coarse_retargeting"
    ]
    fine = json.loads((args.inputs / "em_fine_validation.json").read_text())
    assert fine["fine_valid_geometries"] == 25, "Fine-grid oracle must be complete"
    pool, freq, coarse_networks, run_ids = load_coarse(source)
    _, coarse_duration = original_cost(source, args.coarse_cache)
    solutions = {}
    durations = {}
    for geometry, net, run_id in zip(pool, coarse_networks, run_ids, strict=True):
        path = args.coarse_cache / run_id / "network.s2p"
        meta = json.loads(path.with_name("manifest.json").read_text())
        solutions[(geometry, SCREEN_MESH_MM)] = Solve(net, path, meta)
        durations[run_id] = coarse_duration[run_id]
    for record in fine["records"]:
        geometry = Geometry(**record["geometry"])
        path = args.fine_cache / record["run_id"] / "network.s2p"
        meta = json.loads(path.with_name("manifest.json").read_text())
        solutions[(geometry, FINAL_MESH_MM)] = Solve(read_touchstone(path), path, meta)
        durations[record["run_id"]] = record["engine_seconds"]
    solver = ReplaySolver(freq, solutions)
    prior_model = ResidualModel(pool, freq)
    method_names = ("fixed_early_stop", "physics_prior", "residual_gp")
    cases = []
    for case in retarget["cases"]:
        target = Target(**case["target"])
        fine_rl = np.array(
            [worst_return_loss(solutions[(g, FINAL_MESH_MM)].network, target) for g in pool]
        )
        best = float(np.max(fine_rl))
        fine_feasible = best >= target.return_loss_db
        prior_rl = np.array(
            [worst_return_loss(Network(freq, matrix), target) for matrix in prior_model.prior]
        )
        searches = {
            "fixed_early_stop": ordered_search(solver, target, pool, range(len(pool))),
            "physics_prior": ordered_search(
                solver, target, pool, np.argsort(-prior_rl, kind="stable")
            ),
            "residual_gp": adaptive(solver, target, pool, budget=BUDGET, warmup=4),
        }
        row = {
            "target": case["target"],
            "fine_feasible": bool(fine_feasible),
            "best_fine_rl_db": best,
            "methods": {},
        }
        for name, search in searches.items():
            summary = search.summary()
            attempts = summary["attempts"]
            selected_rl = (
                summary["selected"]["worst_return_loss_db"] if summary["selected"] else None
            )
            assert len(attempts) <= BUDGET
            row["methods"][name] = {
                "confirmed": summary["return_loss_target_met"],
                "selected_fine_rl_db": selected_rl,
                "fine_gap_db": best - selected_rl if selected_rl is not None else None,
                "coarse_calls": sum(a["phase"] != "verification" for a in attempts),
                "fine_calls": sum(a["phase"] == "verification" for a in attempts),
                "total_calls": len(attempts),
                "failed_fine_checks": sum(
                    a["phase"] == "verification" and not a["passed"] for a in attempts
                ),
                "estimated_engine_work_s": sum(durations[a["run_id"]] for a in attempts),
                "attempts": attempts,
            }
        cases.append(row)
    summary = {}
    for method in method_names:
        rows = [c["methods"][method] for c in cases]
        passed = [r for r in rows if r["confirmed"]]
        summary[method] = {
            "fine_confirmed": len(passed),
            "missed_fine_feasible": sum(
                c["fine_feasible"] and not c["methods"][method]["confirmed"] for c in cases
            ),
            "coarse_calls": sum(r["coarse_calls"] for r in rows),
            "fine_calls": sum(r["fine_calls"] for r in rows),
            "total_calls": sum(r["total_calls"] for r in rows),
            "failed_fine_checks": sum(r["failed_fine_checks"] for r in rows),
            "estimated_engine_work_s": sum(r["estimated_engine_work_s"] for r in rows),
            "median_calls_successes": float(np.median([r["total_calls"] for r in passed])),
            "mean_fine_gap_db_successes": float(np.mean([r["fine_gap_db"] for r in passed])),
            "worst_fine_gap_db_successes": float(np.max([r["fine_gap_db"] for r in passed])),
        }
    output = {
        "protocol": {
            "case_count": len(cases),
            "budget_total_evaluations": BUDGET,
            "warmup": 4,
            "scope": "Retrospective independent-target search (no cross-target cache credit). Each coarse/fine geometry is a dual-port solve. The original adaptive design implementation continues after failed fine checks inside total budget. Fine oracle is the complete newly simulated 25-geometry grid. Counterfactual solver work totals charge archived coarse and measured fine engine durations per evaluation, excluding search overhead, parallel host wall time and reuse across targets.",
        },
        "fine_feasible_cases": sum(c["fine_feasible"] for c in cases),
        "oracle_per_target_fine_calls": len(pool),
        "oracle_total_calls": len(pool) * len(cases),
        "oracle_estimated_engine_work_s": sum(row["engine_seconds"] for row in fine["records"])
        * len(cases),
        "methods": summary,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: output[k]
                for k in (
                    "fine_feasible_cases",
                    "oracle_total_calls",
                    "oracle_estimated_engine_work_s",
                    "methods",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
