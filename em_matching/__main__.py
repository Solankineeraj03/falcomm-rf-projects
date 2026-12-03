"""Design, simulate, and export a microstrip matching network."""

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import archive, plot, save_design
from .design import DEFAULT_LENGTHS_MM, DEFAULT_WIDTHS_MM, adaptive, compare, grid
from .geometry import Geometry, export_gds
from .matching import Target, worst_return_loss
from .simulation import DEFAULT_FREQUENCY_HZ, DEFAULT_IMAGE, FINAL_MESH_MM, OpenEMS
from .touchstone import read_touchstone, validate

WORK = Path("work/em")


def solver_options(parser) -> None:
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--native-python", help="Python with openEMS and CSXCAD, or 'current'")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--frequency-grid", nargs=3, metavar=("LOW_GHZ", "HIGH_GHZ", "POINTS"))


def geometry_options(parser) -> None:
    parser.add_argument("--length-mm", type=float, required=True)
    parser.add_argument("--width-mm", type=float, required=True)


def design_options(parser) -> None:
    solver_options(parser)
    parser.add_argument(
        "--target", type=Path, help="JSON return-loss and complex-load specification"
    )
    parser.add_argument("--lengths", type=float, nargs="+", default=DEFAULT_LENGTHS_MM)
    parser.add_argument("--widths", type=float, nargs="+", default=DEFAULT_WIDTHS_MM)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--out", type=Path, default=WORK / "results")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser(
        "benchmark", help="Compare fixed-grid and adaptive full-wave search"
    )
    design_options(benchmark)
    benchmark.add_argument("--workers", type=int, default=3, help="Parallel fixed-grid geometries")
    design = commands.add_parser(
        "design", help="Find and verify a design with a given solver budget"
    )
    design_options(design)
    solve = commands.add_parser(
        "solve", help="Run both openEMS port excitations for a single geometry"
    )
    solver_options(solve)
    geometry_options(solve)
    solve.add_argument("--mesh-mm", type=float, default=FINAL_MESH_MM)
    layout = commands.add_parser("layout", help="Export a geometry to GDS using KLayout")
    geometry_options(layout)
    layout.add_argument("gds", type=Path)
    check = commands.add_parser("check", help="Read and validate a two-port Touchstone file")
    check.add_argument("touchstone", type=Path)
    check.add_argument("--passivity-tolerance", type=float, default=0.02)
    check.add_argument("--target", type=Path)
    args = parser.parse_args()

    def read_target() -> Target:
        return (
            Target(**json.loads(args.target.read_text(encoding="utf-8")))
            if args.target
            else Target()
        )

    if args.command == "layout":
        export_gds(Geometry(args.length_mm, args.width_mm), args.gds)
        print(args.gds)
        return
    if args.command == "check":
        network = read_touchstone(args.touchstone)
        metrics = validate(network, passivity_tolerance=args.passivity_tolerance)
        if args.target:
            metrics["worst_return_loss_db"] = worst_return_loss(network, read_target())
        print(json.dumps(metrics, indent=2))
        return

    frequencies = DEFAULT_FREQUENCY_HZ
    if args.frequency_grid:
        low, high, count = args.frequency_grid
        try:
            count = int(count)
            if count < 2:
                raise ValueError
            frequencies = np.linspace(float(low) * 1e9, float(high) * 1e9, count)
        except ValueError:
            parser.error(
                "--frequency-grid needs two frequencies and an integer point count of at least two"
            )
    solver = OpenEMS(
        args.cache,
        frequencies=frequencies,
        image=args.image,
        native_python=args.native_python,
        threads=args.threads,
        timeout=args.timeout,
    )
    if args.command == "solve":
        solve_result = solver.run(Geometry(args.length_mm, args.width_mm), args.mesh_mm)
        print(solve_result.path)
        return

    target = read_target()
    target.band(solver.frequencies)
    pool = grid(args.lengths, args.widths)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "benchmark":
        if not 1 <= args.workers <= 32:
            parser.error("Use 1 to 32 fixed-grid workers")
        report, proposed, baseline, early = compare(
            solver,
            target,
            pool,
            budget=args.budget,
            warmup=args.warmup,
            workers=args.workers,
        )
        results = [proposed, baseline, early]
        save_design(args.out, baseline, "fixed_grid")
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "evaluation_reduction_pct",
                        "early_stop_evaluation_reduction_pct",
                        "numerical_threshold_met",
                    )
                },
                indent=2,
            )
        )
    else:
        proposed = adaptive(solver, target, pool, budget=args.budget, warmup=args.warmup)
        baseline = None
        results = [proposed]
        report = proposed.summary()
    archive(args.out, results)
    save_design(args.out, proposed, "recommended")
    plot(args.out, target, proposed, baseline)
    report_path = args.out / f"{args.command}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if proposed.selected is None:
        raise SystemExit(f"No verified design met the target. See {report_path}.")
    print(f"Recommended GDS and validation data saved to {args.out}")


if __name__ == "__main__":
    main()
