"""Recalibrate the fixed IHP ensemble on independent, off-grid simulator labels.

This is a separate experiment. It leaves the archived training data and model
unchanged. Run as a module in the locked environment.
"""

import argparse
import math
import platform
import sys
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pa_load_pull.dataset import evaluate, load
from pa_load_pull.ngspice_pa import NgspicePA
from pa_load_pull.search import constraint_mask, load_points, rank_loads
from pa_load_pull.simulators import atomic_json
from pa_load_pull.surrogate import Surrogate
from pa_load_pull.sweep import INPUTS, TARGETS, in_domain

from .paths import ROOT, WORK

CALIBRATION_SEED = 8307
TEST_SEED = 8308
SAMPLE_COUNT = 512
ALPHA = 0.10
SECTOR_COUNT = 12
OUTPUT_THRESHOLD_DBM = -12.0


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sample_points(domain: dict, count: int, seed: int) -> np.ndarray:
    """Uniform continuous operating coordinates and area-uniform passive loads."""
    samples = np.random.Generator(np.random.PCG64(seed)).random((count, 5))
    bounds = np.asarray([domain[key] for key in ("frequency_ghz", "input_power_dbm", "supply_v")])
    operating = bounds[:, 0] + samples[:, :3] * np.ptp(bounds, axis=1)
    gamma = domain["gamma_max"] * np.sqrt(samples[:, 3]) * np.exp(2j * np.pi * samples[:, 4])
    points = np.column_stack((operating, gamma.real, gamma.imag))
    if not in_domain(points, domain).all():
        raise ValueError("Sampled points are outside the archived model domain")
    return points


def sectors(points: np.ndarray) -> np.ndarray:
    """Equal-width bins centered at the original 30-degree sweep angles."""
    phase = np.angle(points[:, 3] + 1j * points[:, 4])
    return np.floor(phase * SECTOR_COUNT / (2 * np.pi) + 0.5).astype(int) % SECTOR_COUNT


def conformal_quantile(scores: np.ndarray) -> np.ndarray:
    """Finite-sample split conformal rank, independently for gain and PAE."""
    count = len(scores)
    rank = math.ceil((count + 1) * (1 - ALPHA))
    if count == 0 or rank > count:
        raise ValueError("Insufficient independent calibration labels for finite interval")
    return np.sort(scores, axis=0)[rank - 1]


def named(values: np.ndarray) -> dict:
    return dict(zip(TARGETS, values.tolist(), strict=True))


def groups(values: np.ndarray, sector_index: np.ndarray, func) -> list[dict]:
    return [
        {
            "sector": i,
            "n": int((sector_index == i).sum()),
            "metrics": named(func(values[sector_index == i])),
        }
        for i in range(SECTOR_COUNT)
        if (sector_index == i).any()
    ]


def wilson_interval_pct(inside: np.ndarray) -> dict:
    """Approximate 95% confidence interval across independent test draws."""
    z = 1.959963984540054
    n = len(inside)
    p = inside.mean(axis=0)
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return {"low": named(100 * (center - radius)), "high": named(100 * (center + radius))}


def score_intervals(
    points: np.ndarray,
    y: np.ndarray,
    prediction: np.ndarray,
    half_width: np.ndarray,
    *,
    iid_test: bool,
) -> dict:
    error = np.abs(prediction - y)
    inside = error <= half_width
    width = 2 * half_width
    sector_index = sectors(points)
    by_sector = groups(inside, sector_index, lambda values: 100 * values.mean(axis=0))
    widths_by_sector = groups(width, sector_index, lambda values: values.mean(axis=0))

    true_feasible = y[:, 2] >= OUTPUT_THRESHOLD_DBM
    screened_feasible = prediction[:, 2] - half_width[:, 2] >= OUTPUT_THRESHOLD_DBM
    true_positive = int((screened_feasible & true_feasible).sum())
    metrics = {
        "rows": len(points),
        "coverage_pct": named(100 * inside.mean(axis=0)),
        "mean_full_width": named(width.mean(axis=0)),
        "median_full_width": named(np.median(width, axis=0)),
        "mae": named(error.mean(axis=0)),
        "coverage_by_sector_pct": by_sector,
        "mean_full_width_by_sector": widths_by_sector,
        "worst_sector_coverage_pct": {
            key: min(row["metrics"][key] for row in by_sector) for key in TARGETS
        },
        "lower_bound_screening": {
            "output_threshold_dbm": OUTPUT_THRESHOLD_DBM,
            "true_feasible_points": int(true_feasible.sum()),
            "screened_feasible_points": int(screened_feasible.sum()),
            "true_positive_points": true_positive,
            "false_positive_points": int((screened_feasible & ~true_feasible).sum()),
            "false_negative_points": int((~screened_feasible & true_feasible).sum()),
            "actual_simulator_verification_still_required": True,
        },
    }
    if iid_test:
        metrics["coverage_wilson_95_pct"] = wilson_interval_pct(inside)
    return metrics


class RecalibratedSurrogate:
    """Retain the fixed model's means and spreads, replacing interval widths."""

    def __init__(self, model, floor, scale, *, directional=False):
        self.model = model
        self.floor = floor
        self.scale = scale
        self.directional = directional

    def predict(self, points):
        mean, spread, _ = self.model.predict(points)
        scale = self.scale[sectors(points)] if self.directional else self.scale
        margin = (np.maximum(spread[:, :2], self.floor) * scale)[:, [0, 1, 0]]
        return mean, spread, margin


def replay_case(model, points, labels, true_feasible) -> dict:
    """Use the actual search ranking and replay at most three stored labels."""
    candidates = rank_loads(model, points, 3, "pae_pct", 1.5, OUTPUT_THRESHOLD_DBM, None)
    mean, _, margin = model.predict(points)
    screen = constraint_mask(mean - margin, OUTPUT_THRESHOLD_DBM, None)
    selected_index = None
    attempts = violations = failed = 0
    selected_ranks = []
    for candidate in candidates:
        point = np.asarray([candidate["point"][key] for key in INPUTS])
        matched = np.flatnonzero(np.all(points == point, axis=1))
        if len(matched) != 1:
            raise ValueError("Ranked load cannot be uniquely matched to its stored simulator label")
        index = int(matched[0])
        selected_ranks.append(index)
        attempts += 1
        if not np.isfinite(labels[index]).all():
            failed += 1
        elif true_feasible[index]:
            selected_index = index
            break
        else:
            violations += 1
    reference_index = (
        int(np.argmax(np.where(true_feasible, labels[:, 1], -np.inf)))
        if true_feasible.any()
        else None
    )
    gap = (
        float(labels[reference_index, 1] - labels[selected_index, 1])
        if reference_index is not None and selected_index is not None
        else None
    )
    converged = np.isfinite(labels).all(axis=1)
    return {
        "actual_feasible_case": reference_index is not None,
        "selected_index": selected_index,
        "direct_reference_index": reference_index,
        "verified_feasible_case": selected_index is not None,
        "reference_pae_pct": float(labels[reference_index, 1])
        if reference_index is not None
        else None,
        "selected_pae_pct": float(labels[selected_index, 1])
        if selected_index is not None
        else None,
        "pae_gap_percentage_points": gap,
        "verification_attempts_replayed": attempts,
        "attempted_candidate_indices": selected_ranks,
        "constraint_violations": violations,
        "failed_solver_labels": failed,
        "screened_feasible_candidates": int(screen.sum()),
        "true_feasible_candidates": int(true_feasible.sum()),
        "false_positive_screened_candidates": int((screen & ~true_feasible & converged).sum()),
        "false_negative_screened_candidates": int((~screen & true_feasible).sum()),
    }


def replay_pool(pool_path: Path, models: dict, domain: dict) -> dict:
    with np.load(pool_path, allow_pickle=False) as data:
        flat_points = data["points"]
        flat_labels = data["targets"]
        offsets = data["case_offsets"]
        operating_points = data["cases"]
    if flat_points.ndim != 2 or flat_points.shape[-1] != len(INPUTS):
        raise ValueError("Expected stored input shape [total candidates, inputs]")
    if flat_labels.shape != (len(flat_points), len(TARGETS)):
        raise ValueError("Stored target shape does not match input shape")
    if not np.array_equal(offsets, np.arange(len(operating_points) + 1) * 129):
        raise ValueError("Expected the original 129 candidate loads per case")
    if len(flat_points) != offsets[-1]:
        raise ValueError("Candidate pool offsets disagree with stored labels")
    points = flat_points.reshape(len(operating_points), 129, len(INPUTS))
    labels = flat_labels.reshape(len(operating_points), 129, len(TARGETS))
    for operating, case_points in zip(operating_points, points, strict=True):
        if not np.array_equal(case_points, load_points(operating, domain["gamma_max"], 7)):
            raise ValueError("Stored geometry differs from original Sobol candidate pool")
    results = {}
    for name, model in models.items():
        cases = []
        for case_points, case_labels in zip(points, labels, strict=True):
            true_feasible = constraint_mask(case_labels, OUTPUT_THRESHOLD_DBM, None)
            cases.append(replay_case(model, case_points, case_labels, true_feasible))
        gaps = [
            r["pae_gap_percentage_points"]
            for r in cases
            if r["pae_gap_percentage_points"] is not None
        ]
        results[name] = {
            "verified_feasible_cases": sum(r["verified_feasible_case"] for r in cases),
            "actual_feasible_cases": sum(r["actual_feasible_case"] for r in cases),
            "missed_reference_feasible_cases": sum(
                r["actual_feasible_case"] and not r["verified_feasible_case"] for r in cases
            ),
            "verification_attempts_replayed": sum(
                r["verification_attempts_replayed"] for r in cases
            ),
            "constraint_violations": sum(r["constraint_violations"] for r in cases),
            "failed_solver_labels": sum(r["failed_solver_labels"] for r in cases),
            "worst_pae_gap_percentage_points": max(gaps) if gaps else None,
            "mean_pae_gap_percentage_points": float(np.mean(gaps)) if gaps else None,
            "cases": cases,
        }
    return {
        "scope": "Retrospective replay against stored ngspice labels; verification counts are simulated query counts, not measured wall times. Direct optimum is over the finite pool. Cases used for secondary comparison only, not interval selection.",
        "pool_sha256": sha256(pool_path),
        "cases": points.shape[0],
        "candidates_per_case": points.shape[1],
        "actual_pool_solver_points": int(np.prod(points.shape[:2])),
        "nonconverged_pool_labels": int((~np.isfinite(labels).all(axis=2)).sum()),
        "ranking": {
            "min_output_power_dbm": OUTPUT_THRESHOLD_DBM,
            "min_gain_db": None,
            "objective": "pae_pct",
            "ensemble_uncertainty_weight": 1.5,
            "verification_budget": 3,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=WORK)
    parser.add_argument(
        "--candidate-pool",
        type=Path,
        help="Optional archived direct search pool for retrospective replay",
    )
    parser.add_argument("--ngspice", default="ngspice")
    parser.add_argument("--models", type=Path, default=ROOT / "work/pa/ihp-models")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    dataset_path = ROOT / "pa_load_pull/results/ihp_load_pull.h5"
    model_path = ROOT / "pa_load_pull/results/ihp_surrogate.pt"
    input_hashes = {"model_sha256": sha256(model_path), "dataset_sha256": sha256(dataset_path)}
    checkpoint = torch.load(model_path, weights_only=True, map_location="cpu")
    model = Surrogate(checkpoint)
    x, y, split, meta = load(dataset_path)
    simulator = NgspicePA(args.ngspice, args.models, args.workers)
    if model.metadata["dataset_id"] != meta["dataset_id"]:
        raise ValueError("Checkpoint/dataset mismatch")
    if simulator.provenance != meta["provenance"]:
        raise ValueError("Recalibration must use the archived dataset's simulator provenance")

    calibration_x = sample_points(meta["domain"], SAMPLE_COUNT, CALIBRATION_SEED)
    new_test_x = sample_points(meta["domain"], SAMPLE_COUNT, TEST_SEED)
    combined_points = np.concatenate((x, calibration_x, new_test_x), axis=0)
    if len(np.unique(combined_points, axis=0)) != len(combined_points):
        raise ValueError("Operating point overlap detected between splits")

    start = perf_counter()
    calibration_y, _, calibration_errors = evaluate(simulator, calibration_x)
    calibration_seconds = perf_counter() - start
    start = perf_counter()
    new_test_y, _, test_errors = evaluate(simulator, new_test_x)
    test_seconds = perf_counter() - start
    calibration_valid = np.asarray([not err for err in calibration_errors])
    new_test_valid = np.asarray([not err for err in test_errors])
    if not calibration_valid.all() or not new_test_valid.all():
        atomic_json(
            args.output_dir / "pa_uncertainty_failed.json",
            {
                "calibration_errors": calibration_errors,
                "test_errors": test_errors,
                "calibration_points": calibration_x.tolist(),
                "test_points": new_test_x.tolist(),
            },
        )
        raise RuntimeError("A solver failure occurred. See the retained per-point error report.")

    floor = np.asarray(checkpoint["uncertainty_floor"])
    cal_mean, cal_spread, _ = model.predict(calibration_x)
    scores = np.abs(calibration_y[:, :2] - cal_mean[:, :2]) / np.maximum(cal_spread[:, :2], floor)
    pooled_scale = conformal_quantile(scores)
    calibration_sectors = sectors(calibration_x)
    directional_scale = np.stack(
        [conformal_quantile(scores[calibration_sectors == index]) for index in range(SECTOR_COUNT)]
    )

    def compare(points: np.ndarray, labels: np.ndarray, *, iid_test: bool) -> tuple[dict, dict]:
        mean, spread, original_width = model.predict(points)
        scaled_spread = np.maximum(spread[:, :2], floor)
        widths = {
            "original": original_width,
            "pooled": (pooled_scale * scaled_spread)[:, [0, 1, 0]],
            "directional": (directional_scale[sectors(points)] * scaled_spread)[:, [0, 1, 0]],
        }
        return (
            {
                name: score_intervals(points, labels, mean, width, iid_test=iid_test)
                for name, width in widths.items()
            },
            {"prediction": mean, **{f"{name}_half_width": width for name, width in widths.items()}},
        )

    new_test, new_test_arrays = compare(new_test_x, new_test_y, iid_test=True)
    heldout = split == 3
    old_test, old_test_arrays = compare(x[heldout], y[heldout], iid_test=False)
    output = {
        "protocol": {
            "distribution": "IID uniform in frequency, drive and supply; uniform area within passive Smith disk",
            "rng": "NumPy PCG64",
            "calibration_seed": CALIBRATION_SEED,
            "test_seed": TEST_SEED,
            "calibration_count": len(calibration_x),
            "new_test_count": len(new_test_x),
            "additional_calibration_solver_points": SAMPLE_COUNT,
            "validation_only_solver_points": SAMPLE_COUNT,
            "nominal_coverage_pct": 100 * (1 - ALPHA),
            "primary_comparison": "Original intervals versus pooled recalibration on the new independent IID test draws",
            "exploratory_comparison": "Directional recalibration on the same independent test draws; no method chosen using test outcomes",
            "sector_count": SECTOR_COUNT,
            "calibration_rule": "Order statistic ceil((n+1)*0.9) of abs(residual)/max(ensemble spread, floor)",
            "directional_rule": "Same order statistic separately within each predeclared 30-degree phase bin",
            "secondary_test": "Original held-out sectors, untouched by this calibration experiment",
            "scope": "Separate output intervals; nominal marginal coverage under exchangeability for new IID points only. Directional group membership is predeclared and its conditional guarantee needs exchangeability within each bin. Original fixed-grid sector data need not be exchangeable with new random calibration points. Wilson intervals reflect finite independent test draws conditional on the calibration artifact, not calibration-sample uncertainty.",
        },
        "environment": {
            "python": sys.version,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "ngspice_workers": args.workers,
        },
        "archive": {
            "dataset_id": meta["dataset_id"],
            **input_hashes,
            "provenance": simulator.provenance,
        },
        "calibration": {
            "original_scale": checkpoint["interval_scale"],
            "pooled_scale": pooled_scale.tolist(),
            "directional_scales": directional_scale.tolist(),
            "uncertainty_floor": floor.tolist(),
            "counts_by_sector": np.bincount(calibration_sectors, minlength=SECTOR_COUNT).tolist(),
            "label_generation_seconds": calibration_seconds,
        },
        "new_iid_test": {"label_generation_seconds": test_seconds, "intervals": new_test},
        "original_heldout_test": {"intervals": old_test},
    }
    if args.candidate_pool:
        output["decision_replay"] = replay_pool(
            args.candidate_pool,
            {
                "original": model,
                "pooled": RecalibratedSurrogate(model, floor, pooled_scale),
                "directional": RecalibratedSurrogate(
                    model, floor, directional_scale, directional=True
                ),
            },
            meta["domain"],
        )
    if (
        sha256(model_path) != input_hashes["model_sha256"]
        or sha256(dataset_path) != input_hashes["dataset_sha256"]
    ):
        raise RuntimeError("Archived model or dataset changed during the experiment")
    np.savez_compressed(
        args.output_dir / "pa_uncertainty_points.npz",
        calibration_points=calibration_x,
        calibration_labels=calibration_y,
        calibration_scores=scores,
        iid_test_points=new_test_x,
        iid_test_labels=new_test_y,
        **{f"iid_{k}": v for k, v in new_test_arrays.items()},
        heldout_points=x[heldout],
        heldout_labels=y[heldout],
        **{f"heldout_{k}": v for k, v in old_test_arrays.items()},
    )
    atomic_json(args.output_dir / "pa_uncertainty.json", output)
    for test_name in ("new_iid_test", "original_heldout_test"):
        print(test_name, flush=True)
        for method, values in output[test_name]["intervals"].items():
            print(
                f"{method}: coverage {values['coverage_pct']}, width {values['mean_full_width']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
