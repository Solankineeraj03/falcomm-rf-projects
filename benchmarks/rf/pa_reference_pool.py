"""Collect truth for the 12 fixed IHP PA candidate pools; separate from timed benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np

from pa_load_pull.dataset import evaluate
from pa_load_pull.ngspice_pa import NgspicePA
from pa_load_pull.search import load_points
from pa_load_pull.sweep import INPUTS, TARGETS, Sweep

from .paths import ROOT, WORK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "pa_run/reference_pool.npz")
    parser.add_argument("--ngspice", default="ngspice")
    parser.add_argument("--models", type=Path, default=ROOT / "work/pa/ihp-models")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cases = np.asarray(json.loads((ROOT / "pa_load_pull/ihp-benchmark-cases.json").read_text()))
    gamma_max = Sweep.read(ROOT / "pa_load_pull/ihp.example.json").domain["gamma_max"]
    solver = NgspicePA(args.ngspice, args.models, args.workers)
    all_points, all_targets, all_dc, all_errors = [], [], [], []
    for index, operating in enumerate(cases):
        points = load_points(operating, gamma_max, 7)
        targets, pdc, errors = evaluate(solver, points)
        all_points.append(points)
        all_targets.append(targets)
        all_dc.append(pdc)
        all_errors.extend(errors)
        print(
            f"Case {index + 1}/{len(cases)}: {sum(not error for error in errors)}/{len(points)} converged",
            flush=True,
        )
    points = np.vstack(all_points)
    targets = np.vstack(all_targets)
    errors = np.asarray(all_errors, dtype=str)
    offsets = np.r_[0, np.cumsum([len(p) for p in all_points])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        points=points,
        targets=targets,
        converged=errors == "",
        errors=errors,
        case_offsets=offsets,
        cases=cases,
        dc_power_w=np.concatenate(all_dc),
        input_names=np.asarray(INPUTS),
        target_names=np.asarray(TARGETS),
    )
    print(
        f"Saved {len(points)} candidate points from {len(cases)} conditions to {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
