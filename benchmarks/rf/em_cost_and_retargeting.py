"""Reconstruct archived full-wave engine cost and replay coarse-mesh RF targets.

Run from the repository root:
    uv run --locked python -m benchmarks.rf.em_cost_and_retargeting

No new EM solves are launched. All predicted and screened results derive from the
original archived two-port S-parameter responses. Wall time of this replay is not
a substitute for simulator wall time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import median

import h5py
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from em_matching.design import maximin_indices
from em_matching.geometry import Geometry
from em_matching.matching import ResidualModel, Target, worst_return_loss
from em_matching.touchstone import Network

from .paths import ROOT, WORK

RESULTS = ROOT / "em_matching" / "results"

# Protocol chosen before evaluating the archived response values:
# 3 separated passband centers x 3 resistance levels x 3 reactance levels.
# The 0.2 GHz band and 18 dB threshold match the original fixture.
CENTERS_GHZ = (2.10, 2.44, 2.78)
LOAD_RESISTANCE_OHM = (20.0, 25.0, 35.0)
LOAD_REACTANCE_OHM = (-10.0, 0.0, 10.0)
WIDTH_GHZ = 0.20
TARGET_DB = 18.0
COARSE_CAP = 15
WARMUP = 4
ENGINE_LINE = re.compile(r"Time for (\d+) iterations with ([\d.]+) cells\s*:\s*([\d.]+) sec")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine_seconds(attempt: dict, expected_backend: dict, cache: Path) -> dict:
    """Parse only elapsed FDTD engine time, excluding setup, launch and I/O."""
    run_id = attempt["run_id"]
    directory = cache / run_id
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["run_id"] != run_id or manifest["backend"] != expected_backend:
        raise ValueError(f"Cache manifest does not match benchmark run: {run_id}")
    for key in ("geometry", "mesh_mm"):
        if manifest["request"][key] != attempt[key]:
            raise ValueError(f"Cache request mismatch for {key}: {run_id}")
    log_path = directory / "solver.log"
    records = ENGINE_LINE.findall(log_path.read_text())
    if len(records) != 2:
        raise ValueError(f"Expected one completion timing for each excited port: {run_id}")
    iterations = [int(n) for n, _, _ in records]
    if iterations != manifest["iteration_counts"]:
        raise ValueError(f"Iteration count differs from manifest: {run_id}")
    return {
        "run_id": run_id,
        "geometry": attempt["geometry"],
        "mesh_mm": attempt["mesh_mm"],
        "requested_threads": manifest["request"]["threads"],
        "port_engine_s": [float(s) for _, _, s in records],
        "fdtd_cells": [int(float(cells)) for _, cells, _ in records],
        "port_iterations": iterations,
        "engine_elapsed_s": round(sum(float(s) for _, _, s in records), 2),
        "log_sha256": sha256(log_path),
    }


def original_cost(benchmark: dict, cache: Path) -> tuple[dict, dict[str, float]]:
    all_attempts = {
        a["run_id"]: a
        for method in ("fixed_grid", "early_stop_grid", "surrogate")
        for a in benchmark[method]["attempts"]
    }
    records = {
        run_id: engine_seconds(a, benchmark["backend"], cache) for run_id, a in all_attempts.items()
    }
    summary = {}
    for method in ("fixed_grid", "early_stop_grid", "surrogate"):
        attempts = [records[a["run_id"]] for a in benchmark[method]["attempts"]]
        if len(attempts) != benchmark[method]["evaluation_count"]:
            raise ValueError("Benchmark evaluation count does not match attempted runs")
        summary[method] = {
            "geometry_evaluations": len(attempts),
            "port_excitations": 2 * len(attempts),
            "summed_engine_elapsed_s": round(sum(a["engine_elapsed_s"] for a in attempts), 2),
            "coarse_engine_elapsed_s": round(
                sum(a["engine_elapsed_s"] for a in attempts if a["mesh_mm"] == 0.64), 2
            ),
            "fine_engine_elapsed_s": round(
                sum(a["engine_elapsed_s"] for a in attempts if a["mesh_mm"] == 0.42), 2
            ),
            "verified_return_loss_db": benchmark[method]["selected"]["worst_return_loss_db"],
        }
    coarse = [a["engine_elapsed_s"] for a in records.values() if a["mesh_mm"] == 0.64]
    exhaustive = summary["fixed_grid"]["summed_engine_elapsed_s"]
    early = summary["early_stop_grid"]["summed_engine_elapsed_s"]
    gp = summary["surrogate"]["summed_engine_elapsed_s"]
    return {
        "target": benchmark["target"],
        "backend": benchmark["backend"],
        "methods": summary,
        "coarse_engine_duration_s": {
            "n": len(coarse),
            "min": min(coarse),
            "median": median(coarse),
            "max": max(coarse),
        },
        "gp_reduction_vs_exhaustive_pct": 100 * (1 - gp / exhaustive),
        "gp_speedup_vs_exhaustive_engine_work": exhaustive / gp,
        "gp_extra_cost_vs_early_stop_pct": 100 * (gp / early - 1),
        "cost_definition": (
            "Sum of logged FDTD engine elapsed seconds for each method's logical "
            "geometry evaluations including both port excitations at 0.64 or 0.42 mm. "
            "These durations were measured in the archived runs. Because search "
            "methods may reuse cache entries and the exhaustive solver supports "
            "parallel workers, this is a reconstruction of serial engine work, "
            "excluding setup, container launch, I/O, cache overhead and model "
            "evaluation. It is not measured end-to-end wall time per method."
        ),
        "run_records": list(records.values()),
    }, {run_id: record["engine_elapsed_s"] for run_id, record in records.items()}


def load_coarse(benchmark: dict) -> tuple[list[Geometry], np.ndarray, list[Network], list[str]]:
    with h5py.File(RESULTS / "sparameters.h5", "r") as data:
        indices = np.flatnonzero(np.isclose(data["mesh_mm"][:], 0.64))
        frequencies = data["frequency_hz"][:]
        rows = {
            Geometry(*data["geometry_mm"][i]): (
                Network(frequencies, data["s"][i], tuple(data["z0_ohm"][i])),
                data["run_id"][i].decode(),
            )
            for i in indices
        }
    pool = [Geometry(**geometry) for geometry in benchmark["grid"]]
    if len(pool) != 25 or set(pool) != set(rows):
        raise ValueError("Coarse archive must cover exactly the declared 25-point pool")
    if any(len(net.z0_ohm) != 2 or not np.allclose(net.z0_ohm, 50) for net, _ in rows.values()):
        raise ValueError("Retargeting requires the archived equal real 50-ohm references")
    return pool, frequencies, [rows[g][0] for g in pool], [rows[g][1] for g in pool]


def rl_values(matrices: np.ndarray, frequency_hz: np.ndarray, target: Target) -> np.ndarray:
    """Apply the same loaded-return-loss expression and band endpoints as the product."""
    return np.array(
        [worst_return_loss(Network(frequency_hz, response), target) for response in matrices]
    )


def sequential(order: np.ndarray, rl: np.ndarray, budget: int) -> tuple[list[int], int | None]:
    attempts = []
    for index in order[:budget]:
        index = int(index)
        attempts.append(index)
        if rl[index] >= TARGET_DB:
            return attempts, index
    return attempts, None


def adaptive_coarse(
    model: ResidualModel,
    target: Target,
    networks: list[Network],
    rl: np.ndarray,
    warmup_indices: list[int],
) -> tuple[list[int], int | None]:
    attempts = list(warmup_indices)
    observed = {i: networks[i] for i in attempts}
    while True:
        ranks, _ = model.rank(target, observed)
        # Mirrors the original acquisition: revisit a known passing candidate for
        # verification or probe an unseen one. At this coarse-only stage, accept
        # the candidate immediately if the archived coarse response passes.
        for candidate in ranks:
            index = int(candidate)
            if index in observed:
                if rl[index] >= TARGET_DB:
                    return attempts, index
                continue
            if len(attempts) < COARSE_CAP:
                attempts.append(index)
                observed[index] = networks[index]
                if rl[index] >= TARGET_DB:
                    return attempts, index
                break
        else:
            return attempts, None


def screening_result(
    attempts: list[int],
    selected: int | None,
    oracle_best: float,
    actual_rl: np.ndarray,
    pool: list[Geometry],
    durations: np.ndarray,
) -> dict:
    return {
        "attempt_indices": attempts,
        "coarse_calls": len(attempts),
        "reconstructed_engine_s": round(float(durations[attempts].sum()), 2),
        "screening_met": selected is not None,
        "selected_geometry": asdict(pool[selected]) if selected is not None else None,
        "selected_worst_band_return_loss_db": float(actual_rl[selected])
        if selected is not None
        else None,
        "regret_to_best_coarse_db": (
            float(oracle_best - actual_rl[selected]) if selected is not None else None
        ),
    }


def error_stats(predicted: np.ndarray, actual: np.ndarray) -> dict:
    error = predicted - actual
    pass_prediction, pass_actual = predicted >= TARGET_DB, actual >= TARGET_DB
    tp = int(np.sum(pass_prediction & pass_actual))
    tn = int(np.sum(~pass_prediction & ~pass_actual))
    fp = int(np.sum(pass_prediction & ~pass_actual))
    fn = int(np.sum(~pass_prediction & pass_actual))
    return {
        "samples": len(error),
        "mae_db": float(np.mean(np.abs(error))),
        "rmse_db": float(np.sqrt(np.mean(error**2))),
        "mean_signed_db": float(np.mean(error)),
        "p95_abs_db": float(np.quantile(np.abs(error), 0.95)),
        "max_abs_db": float(np.max(np.abs(error))),
        "worst_reflection_relative_error_pct": float(
            100
            * np.mean(np.abs(10 ** (-predicted / 20) - 10 ** (-actual / 20)) / 10 ** (-actual / 20))
        ),
        "true_pass": tp,
        "true_fail": tn,
        "false_pass": fp,
        "false_fail": fn,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "classification_accuracy": (tp + tn) / len(error),
    }


def summarize(cases: list[dict], methods: list[str]) -> dict:
    n_feasible = sum(c["coarse_feasible"] for c in cases)
    output = {}
    for method in methods:
        results = [c["methods"][method] for c in cases]
        success = [r for r in results if r["screening_met"]]
        feasible = [r for c, r in zip(cases, results, strict=True) if c["coarse_feasible"]]
        output[method] = {
            "coarse_screening_successes": len(success),
            "coarse_feasible_cases": n_feasible,
            "feasible_case_misses": n_feasible - len(success),
            "success_rate_on_feasible_cases": len(success) / n_feasible,
            "coarse_calls_all_cases": sum(r["coarse_calls"] for r in results),
            "coarse_calls_feasible_cases": sum(r["coarse_calls"] for r in feasible),
            "coarse_calls_success_cases_median": float(median(r["coarse_calls"] for r in success))
            if success
            else None,
            "coarse_calls_success_cases_mean": float(np.mean([r["coarse_calls"] for r in success]))
            if success
            else None,
            "reconstructed_engine_s_all_cases": round(
                sum(r["reconstructed_engine_s"] for r in results), 2
            ),
            "reconstructed_engine_s_feasible_cases": round(
                sum(r["reconstructed_engine_s"] for r in feasible), 2
            ),
            "reconstructed_engine_s_success_cases_median": float(
                median(r["reconstructed_engine_s"] for r in success)
            )
            if success
            else None,
            "mean_coarse_regret_db_success_cases": float(
                np.mean([r["regret_to_best_coarse_db"] for r in success])
            )
            if success
            else None,
            "max_coarse_regret_db_success_cases": max(
                r["regret_to_best_coarse_db"] for r in success
            )
            if success
            else None,
        }
    return output


def retarget(benchmark: dict, durations_by_id: dict[str, float]) -> dict:
    pool, frequencies, networks, ids = load_coarse(benchmark)
    durations = np.array([durations_by_id[run_id] for run_id in ids])
    model = ResidualModel(pool, frequencies)
    warmup = maximin_indices(model.x, WARMUP)
    original_warmup = [
        a["run_id"] for a in benchmark["surrogate"]["attempts"] if a["phase"] == "warmup"
    ]
    if [ids[i] for i in warmup] != original_warmup:
        raise ValueError("The replay did not recover the original warm-up policy")
    holdout = [i for i in range(len(pool)) if i not in warmup]
    gp_matrices, _ = model.predict({i: networks[i] for i in warmup})
    all_prediction = {"prior": [], "residual_gp": []}
    all_actual = []
    cases = []
    methods = ["exhaustive_oracle", "fixed_early_stop", "physics_prior", "residual_gp"]
    for center, resistance, reactance in product(
        CENTERS_GHZ, LOAD_RESISTANCE_OHM, LOAD_REACTANCE_OHM
    ):
        target = Target(
            low_ghz=round(center - WIDTH_GHZ / 2, 2),
            high_ghz=round(center + WIDTH_GHZ / 2, 2),
            return_loss_db=TARGET_DB,
            load_r_ohm=resistance,
            load_x_ohm=reactance,
        )
        actual = np.array([worst_return_loss(network, target) for network in networks])
        prediction_prior = rl_values(model.prior, frequencies, target)
        prediction_gp = rl_values(gp_matrices, frequencies, target)
        all_actual.extend(actual[holdout].tolist())
        all_prediction["prior"].extend(prediction_prior[holdout].tolist())
        all_prediction["residual_gp"].extend(prediction_gp[holdout].tolist())
        best = int(np.argmax(actual))
        feasible = bool(actual[best] >= TARGET_DB)
        results = {
            "exhaustive_oracle": (list(range(len(pool))), best if feasible else None),
            "fixed_early_stop": sequential(np.arange(len(pool)), actual, COARSE_CAP),
            "physics_prior": sequential(
                np.argsort(-prediction_prior, kind="stable"), actual, COARSE_CAP
            ),
            "residual_gp": adaptive_coarse(model, target, networks, actual, warmup),
        }
        cases.append(
            {
                "target": asdict(target),
                "coarse_feasible": feasible,
                "passing_geometries": int(np.sum(actual >= TARGET_DB)),
                "oracle_best_coarse_rl_db": float(actual[best]),
                "oracle_best_geometry": asdict(pool[best]),
                "holdout_prediction_metrics": {
                    "prior": error_stats(prediction_prior[holdout], actual[holdout]),
                    "residual_gp": error_stats(prediction_gp[holdout], actual[holdout]),
                },
                "methods": {
                    name: screening_result(
                        attempts, selected, float(actual[best]), actual, pool, durations
                    )
                    for name, (attempts, selected) in results.items()
                },
            }
        )
    return {
        "protocol": {
            "centers_ghz": CENTERS_GHZ,
            "width_ghz": WIDTH_GHZ,
            "resistance_ohm": LOAD_RESISTANCE_OHM,
            "reactance_ohm": LOAD_REACTANCE_OHM,
            "return_loss_target_db": TARGET_DB,
            "targets": len(cases),
            "coarse_mesh_mm": 0.64,
            "pool": [asdict(g) for g in pool],
            "warmup_indices": warmup,
            "geometry_holdout_count": len(holdout),
            "guided_coarse_call_cap": COARSE_CAP,
            "description": (
                "Retrospective coarse screening using independently excited two-port "
                "S-parameters. Every target is a new search with no data carried "
                "across targets. The exhaustive 25-call reference determines if a "
                "passing geometry exists in the finite pool. Fixed grid, physics-only "
                "prior ordering, and residual GP share a 15-call coarse cap. "
                "GP uses 4 original maximin warm-ups and then refits after probes. "
                "Screening requires observed coarse return loss >=18 dB; no fine-mesh "
                "attempts are assumed for this broader sweep. Prior/GP error metrics "
                "use only the same 21 held-out geometries after the 4 warmup calls. "
                "The 567 retargeted predictions are correlated; they are recalculations "
                "of the same archived S-matrices, not independent EM simulations. "
                "Reconstructed engine cost charges each logical coarse call using "
                "its archived measured duration, excluding inference/setup and "
                "parallelism; no new runtime claimed."
            ),
        },
        "coarse_feasible_cases": sum(c["coarse_feasible"] for c in cases),
        "methods": summarize(cases, methods),
        "holdout_model_metrics_all_targets": {
            name: error_stats(np.array(pred), np.array(all_actual))
            for name, pred in all_prediction.items()
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-cache", type=Path, default=WORK / "coarse")
    parser.add_argument("--output", type=Path, default=WORK / "em_cost_and_retargeting.json")
    args = parser.parse_args()
    benchmark = json.loads((RESULTS / "benchmark.json").read_text())
    original, durations = original_cost(benchmark, args.coarse_cache)
    with threadpool_limits(limits=1):
        retargeting = retarget(benchmark, durations)
    result = {
        "source": {
            "benchmark_json_sha256": sha256(RESULTS / "benchmark.json"),
            "sparameters_h5_sha256": sha256(RESULTS / "sparameters.h5"),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "original_archived_cost": original,
        "coarse_retargeting": retargeting,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "original_methods": original["methods"],
                "retargeting_feasible_cases": retargeting["coarse_feasible_cases"],
                "retargeting_methods": retargeting["methods"],
                "holdout_metrics": retargeting["holdout_model_metrics_all_targets"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
