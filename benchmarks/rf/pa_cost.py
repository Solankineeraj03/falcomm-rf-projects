"""Cold IHP PA cost benchmark. Run as a module from the repository root."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
from hashlib import file_digest
from pathlib import Path
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from pa_load_pull.benchmark import benchmark
from pa_load_pull.dataset import generate, load
from pa_load_pull.ngspice_pa import NgspicePA
from pa_load_pull.search import constraint_mask
from pa_load_pull.simulators import atomic_json
from pa_load_pull.surrogate import Surrogate, train
from pa_load_pull.sweep import Sweep, dbm_to_w

from .paths import ROOT, WORK

RUN = subprocess.run


class AccountingPA(NgspicePA):
    """Count actual batch calls, operating points, and native simulation process launches."""

    def __init__(self, *args, keep_values=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock = Lock()
        self.calls = 0
        self.points = 0
        self.launches = 0
        self.seconds = 0.0
        self.keep_values = keep_values
        self.trace = []

    def _counted_run(self, command, *args, **kwargs):
        if "-b" in command:
            with self.lock:
                self.launches += 1
        return RUN(command, *args, **kwargs)

    def run(self, points):
        self.calls += 1
        self.points += len(points)
        start = perf_counter()
        # All simulator batches are sequential here; native processes within one batch
        # run concurrently and count their launches under a lock. Version probes are
        # outside this context. Retried transient launches count as additional launches.
        with patch("pa_load_pull.ngspice_pa.subprocess.run", self._counted_run):
            pout, pdc, errors = super().run(points)
        elapsed = perf_counter() - start
        self.seconds += elapsed
        if self.keep_values:
            self.trace.append((points.copy(), pout.copy(), pdc.copy(), list(errors)))
        return pout, pdc, errors

    def accounting(self):
        return {
            "backend_batch_calls": self.calls,
            "operating_points": self.points,
            "native_ngspice_transient_launches": self.launches,
            "retries": self.launches - self.points,
            "solver_batch_wall_seconds": self.seconds,
        }


def summarize_method(report, method, backend):
    results = [case[method] for case in report["cases"]]
    wall_times = [r["elapsed_ms"] / 1000 for r in results]
    verified = [r["elapsed_ms"] / 1000 for r in results if r["selected"]]
    return {
        **report["search_summary"][method],
        **backend.accounting(),
        "total_online_seconds": sum(wall_times),
        "mean_all_case_seconds": statistics.mean(wall_times),
        "median_verified_case_seconds": statistics.median(verified) if verified else None,
        "false_feasible_cases_after_verification": sum(
            bool(case[method]["selected"]) and not bool(case["direct"]["selected"])
            for case in report["cases"]
        ),
        "reference_best_matches": sum(
            r.get("pae_gap_pp") is not None and abs(r["pae_gap_pp"]) < 1e-8 for r in results
        ),
        "rejected_candidate_verifications": sum(r["constraint_violations"] for r in results),
        "per_case_seconds": wall_times,
    }


def feasibility(model, direct, target):
    """Candidate-level classification using each complete direct-search pool.

    This is separate from final simulator-verified recommendations. The mean and
    lower empirical bound are tested against the same simulated candidate truth.
    """
    points = np.concatenate([r[0] for r in direct.trace])
    pout = np.concatenate([r[1] for r in direct.trace])
    pdc = np.concatenate([r[2] for r in direct.trace])
    errors = [err for r in direct.trace for err in r[3]]
    pae = 100 * (dbm_to_w(pout) - dbm_to_w(points[:, 1])) / pdc
    y = np.column_stack((pout - points[:, 1], pae, pout))
    good = (
        np.asarray([not err for err in errors])
        & np.isfinite(y).all(axis=1)
        & (pdc > 0)
        & (pae <= 100.001)
    )
    points, y = points[good], y[good]
    pred, spread, interval = model.predict(points)
    actual = constraint_mask(y, target, None)
    data = {
        "converged_candidates": len(y),
        "actual_feasible": int(actual.sum()),
        "actual_infeasible": int((~actual).sum()),
    }
    for name, estimates in (
        ("predicted_mean", pred),
        ("predicted_lower_empirical_bound", pred - interval),
    ):
        feasible = constraint_mask(estimates, target, None)
        tp = int((feasible & actual).sum())
        fp = int((feasible & ~actual).sum())
        fn = int((~feasible & actual).sum())
        tn = int((~feasible & ~actual).sum())
        data[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision_pct": 100 * tp / (tp + fp) if tp + fp else None,
            "recall_pct": 100 * tp / (tp + fn) if tp + fn else None,
            "false_positive_rate_pct": 100 * fp / (fp + tn) if fp + tn else None,
        }
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "pa_run")
    parser.add_argument("--ngspice", default="ngspice")
    parser.add_argument("--models", type=Path, default=ROOT / "work/pa/ihp-models")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = out / "ihp_load_pull.h5"
    checkpoint = out / "ihp_surrogate.pt"
    train_report = out / "ihp_metrics.json"
    report_path = out / "ihp_benchmark.json"
    cost_path = out / "cost.json"
    backend = AccountingPA(args.ngspice, args.models.resolve(), args.workers)
    spec = Sweep.read(ROOT / "pa_load_pull/ihp.example.json")
    print("Starting fresh generation: 2880 IHP operating points", flush=True)
    start = perf_counter()
    metadata = generate(data, spec, backend, out / "checkpoints")
    generation_time = perf_counter() - start
    if metadata["rows"] != metadata["converged_rows"] or metadata["rows"] != backend.points:
        raise RuntimeError("Incomplete fresh simulation sweep")
    generation = {
        "seconds": generation_time,
        **backend.accounting(),
        "rows": metadata["rows"],
        "converged_rows": metadata["converged_rows"],
    }
    print(json.dumps(generation, indent=2), flush=True)
    start = perf_counter()
    training_metrics = train(
        data, checkpoint, train_report, epochs=190, members=4, seed=23, threads=args.threads
    )
    training_seconds = perf_counter() - start
    training = {
        "seconds": training_seconds,
        "cpu_threads": args.threads,
        "model_bytes": checkpoint.stat().st_size,
        "metrics": training_metrics["test_mae"],
        "best_epochs": training_metrics["training"]["best_epochs"],
    }
    print(json.dumps(training, indent=2), flush=True)
    report = {
        "environment": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "torch_version": str(torch.__version__),
            "ngspice_version": backend.provenance["version"],
            "ngspice_workers": args.workers,
            "torch_threads": args.threads,
        },
        "dataset_id": metadata["dataset_id"],
        "provenance": backend.provenance,
        "offline_generation": generation,
        "training": training,
        "offline_total_seconds": generation_time + training_seconds,
    }
    atomic_json(cost_path, report)
    cases = [
        tuple(map(float, row))
        for row in json.loads((ROOT / "pa_load_pull/ihp-benchmark-cases.json").read_text())
    ]
    backends = {}

    def make_backend(method):
        backends[method] = AccountingPA(
            args.ngspice, args.models.resolve(), args.workers, keep_values=(method == "direct")
        )
        return backends[method]

    start = perf_counter()
    model = Surrogate.read(checkpoint)
    model_load_seconds = perf_counter() - start
    print("Starting 12-case same-pool decision benchmark", flush=True)
    start = perf_counter()
    results = benchmark(
        model,
        data,
        make_backend,
        cases,
        off_grid_power=7,
        pool_power=7,
        budget=3,
        min_output_power_dbm=-12.0,
        min_gain_db=None,
    )
    decision_benchmark_seconds = perf_counter() - start
    with checkpoint.open("rb") as file:
        results["model_sha256"] = file_digest(file, "sha256").hexdigest()
    atomic_json(report_path, results)
    online = {
        name: summarize_method(results, name, backends[name])
        for name in ("surrogate", "interpolation", "direct")
    }
    per_case_savings = (
        online["direct"]["mean_all_case_seconds"] - online["surrogate"]["mean_all_case_seconds"]
    )
    points_per_case_savings = (
        online["direct"]["simulator_points"] - online["surrogate"]["simulator_points"]
    ) / len(cases)
    validation = backends["off_grid"].accounting()
    # This estimate assumes the observed average case mix repeats. Interpolation and
    # surrogate share the generated dataset, while direct search does not require it.
    report.update(
        {
            "off_grid_accuracy": results["off_grid_accuracy"],
            "off_grid_accounting": backends["off_grid"].accounting(),
            "online": online,
            "offline_total_seconds": generation_time + training_seconds,
            "model_load_seconds": model_load_seconds,
            "decision_benchmark_seconds_including_off_grid": decision_benchmark_seconds,
            "candidate_feasibility": feasibility(model, backends["direct"], -12.0),
            "amortization": {
                "case_mix": "Repeated 12-case benchmark mix; expected-value estimate",
                "estimated_time_break_even_cases": math.ceil(
                    (generation_time + training_seconds + model_load_seconds) / per_case_savings
                )
                if per_case_savings > 0
                else None,
                "estimated_operating_point_break_even_cases": math.ceil(
                    backend.points / points_per_case_savings
                ),
                "estimated_time_break_even_cases_with_off_grid_solver_overhead": math.ceil(
                    (
                        generation_time
                        + training_seconds
                        + model_load_seconds
                        + validation["solver_batch_wall_seconds"]
                    )
                    / per_case_savings
                )
                if per_case_savings > 0
                else None,
                "estimated_operating_point_break_even_cases_with_off_grid_validation": math.ceil(
                    (backend.points + validation["operating_points"]) / points_per_case_savings
                ),
                "mean_per_case_time_saving_seconds": per_case_savings,
                "mean_per_case_operating_point_saving": points_per_case_savings,
                "repeated_12_case_batches": [
                    {
                        "cases": len(cases) * n,
                        "surrogate_total_seconds": generation_time
                        + training_seconds
                        + model_load_seconds
                        + n * online["surrogate"]["total_online_seconds"],
                        "direct_total_seconds": n * online["direct"]["total_online_seconds"],
                        "surrogate_total_operating_points": backend.points
                        + n * online["surrogate"]["simulator_points"],
                        "direct_total_operating_points": n * online["direct"]["simulator_points"],
                    }
                    for n in (1, 2, 5, 10, 25)
                ],
            },
        }
    )
    atomic_json(cost_path, report)
    x, y, splits, meta = load(data)
    old_x, old_y, old_splits, old_meta = load(ROOT / "pa_load_pull/results/ihp_load_pull.h5")
    comparison = {
        "same_dataset_id": meta["dataset_id"] == old_meta["dataset_id"],
        "same_inputs": bool(np.array_equal(x, old_x)),
        "same_splits": bool(np.array_equal(splits, old_splits)),
        "max_absolute_target_difference": dict(
            zip(meta["targets"], np.max(np.abs(y - old_y), axis=0).tolist(), strict=True)
        ),
    }
    report["archived_dataset_replay_check"] = comparison
    atomic_json(cost_path, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "online",
                    "amortization",
                    "candidate_feasibility",
                    "archived_dataset_replay_check",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    print("Final report:", cost_path, flush=True)


if __name__ == "__main__":
    main()
