"""Evaluate the calibrated PA surrogate and export PA/EM prediction parity arrays."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from em_matching.design import maximin_indices
from em_matching.matching import ResidualModel, Target, worst_return_loss
from pa_load_pull.benchmark import Interpolation, score_case, summarize
from pa_load_pull.dataset import load
from pa_load_pull.surrogate import Surrogate

from .em_cost_and_retargeting import load_coarse, rl_values
from .pa_cost import AccountingPA, summarize_method
from .paths import ARCHIVE, ROOT, WORK


class ArchivedPool:
    """Serve stored simulator outputs through the normal decision benchmark interface."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.rows = {
                self.key(point): (target[2], dc, str(error))
                for point, target, dc, error in zip(
                    data["points"], data["targets"], data["dc_power_w"], data["errors"], strict=True
                )
            }
        if len(self.rows) != 12 * 129:
            raise ValueError("Expected the complete 12-condition reference pool")

    @staticmethod
    def key(point):
        # The Sobol pool is deterministic, but trigonometric evaluation can vary
        # by a few floating-point ulps between platforms.
        return tuple(np.round(point, 12))

    def run(self, points):
        records = [self.rows[self.key(point)] for point in points]
        pout, pdc, errors = zip(*records, strict=True)
        return np.asarray(pout), np.asarray(pdc), list(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=WORK)
    parser.add_argument("--ngspice", default="ngspice")
    parser.add_argument("--models", type=Path, default=ROOT / "work/pa/ihp-models")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--replay", action="store_true", help="Use archived ngspice labels; omit timing claims"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archived = ROOT / "pa_load_pull/results"
    uncertainty = json.loads((args.inputs / "pa_uncertainty.json").read_text())
    initial = json.loads((args.inputs / "pa_run/cost.json").read_text())
    checkpoint = torch.load(archived / "ihp_surrogate.pt", map_location="cpu", weights_only=True)
    checkpoint["interval_scale"] = uncertainty["calibration"]["pooled_scale"]
    checkpoint["metadata"]["final_recalibration"] = {
        "protocol": uncertainty["protocol"],
        "calibration": uncertainty["calibration"],
    }
    final_checkpoint = args.output_dir / "pa_final_calibrated.pt"
    torch.set_num_threads(1)
    torch.save(checkpoint, final_checkpoint)
    start = perf_counter()
    model = Surrogate.read(final_checkpoint)
    model_load_time = perf_counter() - start
    x, y, split, meta = load(archived / "ihp_load_pull.h5")
    baseline = Interpolation(x[split == 0], y[split == 0], meta["domain"])
    with np.load(args.inputs / "pa_uncertainty_points.npz") as v:
        points, labels = v["iid_test_points"], v["iid_test_labels"]
        predicted, _, intervals = model.predict(points)
        np.testing.assert_allclose(predicted, v["iid_prediction"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(intervals, v["iid_pooled_half_width"], rtol=1e-5, atol=1e-5)
    idw = baseline.predict(points)
    accuracy = {}
    for name, values in [("ensemble", predicted), ("interpolation", idw)]:
        err = values - labels
        accuracy[name] = {
            "gain_mae_db": float(np.abs(err[:, 0]).mean()),
            "pae_mae_pp": float(np.abs(err[:, 1]).mean()),
            "r2_gain": float(
                1 - (err[:, 0] ** 2).sum() / ((labels[:, 0] - labels[:, 0].mean()) ** 2).sum()
            ),
            "r2_pae": float(
                1 - (err[:, 1] ** 2).sum() / ((labels[:, 1] - labels[:, 1].mean()) ** 2).sum()
            ),
        }
    accuracy["ensemble"]["gain_linear_mre_pct"] = float(
        100 * np.mean(np.abs(10 ** ((predicted[:, 0] - labels[:, 0]) / 10) - 1))
    )
    accuracy["ensemble"]["coverage_pct"] = (
        100 * np.mean(np.abs(predicted - labels) <= intervals, axis=0)
    ).tolist()
    accuracy["ensemble"]["mean_full_width"] = (2 * intervals.mean(axis=0)).tolist()
    accuracy["test_points"] = len(points)
    print("Final test accuracy", json.dumps(accuracy), flush=True)
    if args.replay:
        backend = ArchivedPool(args.inputs / "pa_run/reference_pool.npz")
        backends = dict.fromkeys(("surrogate", "interpolation", "direct"), backend)
    else:
        backends = {
            method: AccountingPA(args.ngspice, args.models, workers=args.workers)
            for method in ("surrogate", "interpolation", "direct")
        }
        if any(backend.provenance != meta["provenance"] for backend in backends.values()):
            raise ValueError("The simulator must match the archived model and dataset provenance")
    cases = [
        tuple(row)
        for row in json.loads((ROOT / "pa_load_pull/ihp-benchmark-cases.json").read_text())
    ]
    scored = [score_case(model, baseline, backends, case, 7, 3, (-12.0, None)) for case in cases]
    report = {"cases": scored, "search_summary": summarize(scored)}
    online = (
        {method: summarize_method(report, method, backend) for method, backend in backends.items()}
        if not args.replay
        else None
    )
    setup = (
        initial["offline_total_seconds"]
        + uncertainty["calibration"]["label_generation_seconds"]
        + model_load_time
    )
    setup_points = (
        initial["offline_generation"]["operating_points"]
        + uncertainty["protocol"]["additional_calibration_solver_points"]
    )
    if args.replay:
        for row in scored:
            for method in backends:
                row[method].pop("elapsed_ms")
        for method in report["search_summary"].values():
            for key in tuple(method):
                if "ms" in key or "time" in key:
                    method.pop(key)
        result = {
            "scope": "Archived label replay; no fresh simulator or timing measurements",
            "test_accuracy": accuracy,
            "search_summary": report["search_summary"],
            "case_results": scored,
            "checkpoint": final_checkpoint.name,
        }
    else:
        time_saving = (
            online["direct"]["mean_all_case_seconds"] - online["surrogate"]["mean_all_case_seconds"]
        )
        point_saving = (
            online["direct"]["simulator_points"] - online["surrogate"]["simulator_points"]
        ) / len(cases)
        result = {
            "test_accuracy": accuracy,
            "online": online,
            "case_results": scored,
            "setup": {
                "label_seconds": initial["offline_generation"]["seconds"],
                "training_seconds": initial["training"]["seconds"],
                "recalibration_seconds": uncertainty["calibration"]["label_generation_seconds"],
                "load_seconds": model_load_time,
                "seconds": setup,
                "points": setup_points,
            },
            "amortization": {
                "time_break_even_queries": math.ceil(setup / time_saving)
                if time_saving > 0
                else None,
                "solver_point_break_even_queries": math.ceil(setup_points / point_saving)
                if point_saving > 0
                else None,
                "query_mix": "same 12-case distribution; no cross-query caching; separate validation labels excluded",
            },
            "checkpoint": str(final_checkpoint.name),
        }
    # Final EM model comparison: same four warm-ups, 21 held-out geometries, all 27 targets.
    archive_bench = json.loads((ROOT / "em_matching/results/benchmark.json").read_text())
    em_pool, freq, networks, ids = load_coarse(archive_bench)
    gp = ResidualModel(em_pool, freq)
    warmup = maximin_indices(gp.x, 4)
    holdout = [i for i in range(len(em_pool)) if i not in warmup]
    matrices, _ = gp.predict({i: networks[i] for i in warmup})
    reference = []
    prior_prediction = []
    gp_prediction = []
    retarget = json.loads((args.inputs / "em_cost_and_retargeting.json").read_text())[
        "coarse_retargeting"
    ]
    for case in retarget["cases"]:
        target = Target(**case["target"])
        reference.extend([worst_return_loss(networks[i], target) for i in holdout])
        prior_prediction.extend(rl_values(gp.prior, freq, target)[holdout])
        gp_prediction.extend(rl_values(matrices, freq, target)[holdout])
    np.savez_compressed(
        args.output_dir / "final_predictions.npz",
        pa_reference=labels,
        pa_ensemble=predicted,
        pa_interpolation=idw,
        em_reference=reference,
        em_prior=prior_prediction,
        em_gp=gp_prediction,
    )
    filename = "replay_benchmark.json" if args.replay else "final_benchmark.json"
    (args.output_dir / filename).write_text(json.dumps(result, indent=2) + "\n")
    if args.replay:
        print(json.dumps(result["search_summary"], indent=2), flush=True)
        return
    print(
        "Final online",
        json.dumps(
            {
                k: {
                    a: v[a]
                    for a in (
                        "verified_cases",
                        "simulator_points",
                        "median_verified_case_ms",
                        "total_online_seconds",
                        "max_pae_gap_pp",
                        "missed_reference_feasible_cases",
                        "false_feasible_cases_after_verification",
                    )
                }
                for k, v in online.items()
            },
            indent=2,
        ),
        flush=True,
    )
    print("Final amortization", result["setup"], result["amortization"], flush=True)


if __name__ == "__main__":
    main()
