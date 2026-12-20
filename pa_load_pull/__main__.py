"""Generate data, train and verify the PA load-pull surrogate."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .benchmark import benchmark, default_cases
from .dataset import generate, load
from .ngspice_pa import NgspicePA
from .search import recommendation, verify
from .simulators import BehavioralPA, KeysightADS, atomic_json
from .surrogate import Surrogate, train
from .sweep import Sweep

WORK = Path("work/pa")
RESULTS = Path(__file__).parent / "results"
IHP_SWEEP = Path(__file__).with_name("ihp.example.json")


def simulator(args, cache=None):
    if args.ads_config:
        return KeysightADS(args.ads_config, cache or args.cache / "ads", args.ads_workers)
    if args.ngspice_models:
        return NgspicePA(args.ngspice_executable, args.ngspice_models, args.ngspice_workers)
    return BehavioralPA()


def dataset_options(parser):
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--ads-config", type=Path, help="Use a licensed ADS installation")
    backends.add_argument(
        "--ngspice-models", type=Path, help="Use the pinned IHP HBT model directory"
    )
    parser.add_argument("--ads-workers", type=int, default=1)
    parser.add_argument("--ngspice-executable", default="ngspice")
    parser.add_argument("--ngspice-workers", type=int, default=1)
    parser.add_argument("--cache", type=Path, default=WORK / "checkpoints")


def parity_plot(dataset: Path, model: Surrogate, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y, splits, meta = load(dataset)
    if meta["dataset_id"] != model.metadata["dataset_id"]:
        raise ValueError("The model and plot dataset must have the same dataset ID")
    test = splits == 3
    pred, _, _ = model.predict(x[test])
    truth = y[test]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), layout="constrained")
    labels = ("Gain (dB)", "Power-added efficiency (%)")
    for index, (ax, label) in enumerate(zip(axes, labels, strict=True)):
        lo = min(truth[:, index].min(), pred[:, index].min())
        hi = max(truth[:, index].max(), pred[:, index].max())
        ax.scatter(truth[:, index], pred[:, index], s=8, alpha=0.22, color="#087d93", linewidth=0)
        ax.plot([lo, hi], [lo, hi], color="#142438", alpha=0.7, lw=1)
        mae = np.mean(np.abs(pred[:, index] - truth[:, index]))
        unit = "dB" if index == 0 else "percentage points"
        ax.set(
            title=f"MAE {mae:.3f} {unit}", xlabel=f"Simulated {label}", ylabel=f"Predicted {label}"
        )
        ax.grid(alpha=0.2)
    fig.suptitle(f"PA surrogate on {len(truth):,} held-out load-region points")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_benchmark(args) -> None:
    model = Surrogate.read(args.model)
    circuit_sim = args.ads_config is not None or args.ngspice_models is not None
    cases = (
        [tuple(map(float, row)) for row in json.loads(args.cases.read_text(encoding="utf-8"))]
        if args.cases
        else default_cases(model.metadata["domain"], compact=circuit_sim)
    )
    if not 1 <= args.threads <= 32:
        raise ValueError("Use 1–32 CPU threads")
    torch.set_num_threads(args.threads)
    # Each method gets an empty ADS cache so a reference solve cannot speed up verification.
    args.cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="benchmark-", dir=args.cache) as cold_cache:
        report = benchmark(
            model,
            args.dataset,
            lambda method: simulator(args, Path(cold_cache) / method),
            cases,
            off_grid_power=args.off_grid_power
            if args.off_grid_power is not None
            else (4 if circuit_sim else 12),
            pool_power=args.pool_power
            if args.pool_power is not None
            else (5 if circuit_sim else 11),
            budget=args.verification_budget,
            min_output_power_dbm=args.min_output_power_dbm,
            min_gain_db=args.min_gain_db,
        )
    with args.model.open("rb") as model_file:
        report["model_sha256"] = file_digest(model_file, "sha256").hexdigest()
    atomic_json(args.output, report)
    print(
        json.dumps({key: report[key] for key in ("off_grid_accuracy", "search_summary")}, indent=2)
    )
    print(f"Saved benchmark to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "generate", help="Generate a resumable HDF5 operating-point dataset"
    )
    dataset_options(build)
    build.add_argument("--spec", type=Path, help="JSON overrides for the sweep axes and sectors")
    build.add_argument("--dataset", type=Path, default=WORK / "load_pull.h5")
    build.add_argument("--chunk-size", type=int, default=256)

    fit = commands.add_parser("train", help="Train and score the PyTorch ensemble")
    fit.add_argument("--dataset", type=Path, default=WORK / "load_pull.h5")
    fit.add_argument("--model", type=Path, default=WORK / "surrogate.pt")
    fit.add_argument("--report", type=Path, default=WORK / "metrics.json")
    fit.add_argument("--plot", type=Path)
    fit.add_argument("--epochs", type=int, default=190)
    fit.add_argument("--members", type=int, default=4)
    fit.add_argument("--threads", type=int, default=1)
    fit.add_argument("--seed", type=int, default=23)

    search = commands.add_parser(
        "verify", help="Prioritize novel loads and verify them in the simulator"
    )
    dataset_options(search)
    search.add_argument("--model", type=Path, default=WORK / "surrogate.pt")
    search.add_argument("--output", type=Path, default=WORK / "verification.json")
    search.add_argument("--frequency-ghz", type=float, default=2.45)
    search.add_argument("--input-power-dbm", type=float, default=4.0)
    search.add_argument("--supply-v", type=float, default=4.0)
    search.add_argument("--min-output-power-dbm", type=float, default=None)
    search.add_argument("--min-gain-db", type=float, default=None)
    search.add_argument(
        "--objective", choices=("gain_db", "pae_pct", "output_power_dbm"), default="pae_pct"
    )
    search.add_argument("--beta", type=float, default=1.5)
    search.add_argument("--count", type=int, default=8)

    bench = commands.add_parser(
        "benchmark", help="Compare off-grid accuracy and simulator-verified load selection"
    )
    dataset_options(bench)
    bench.add_argument("--dataset", type=Path, default=RESULTS / "behavioral_load_pull.h5")
    bench.add_argument("--model", type=Path, default=RESULTS / "behavioral_surrogate.pt")
    bench.add_argument("--output", type=Path, default=WORK / "benchmark.json")
    bench.add_argument(
        "--cases", type=Path, help="JSON rows of [frequency GHz, drive dBm, supply V]"
    )
    bench.add_argument("--off-grid-power", type=int, help="Log2 of accuracy sample count")
    bench.add_argument(
        "--pool-power", type=int, help="Log2 of Sobol load count, plus a match at Γ=0"
    )
    bench.add_argument("--verification-budget", type=int, default=1)
    bench.add_argument("--min-output-power-dbm", type=float, default=17.0)
    bench.add_argument("--min-gain-db", type=float)
    bench.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    if args.command == "generate":
        spec = args.spec or (IHP_SWEEP if args.ngspice_models else None)
        metadata = generate(
            args.dataset, Sweep.read(spec), simulator(args), args.cache, args.chunk_size
        )
        print(json.dumps(metadata, indent=2))
        if metadata["converged_rows"] != metadata["rows"]:
            raise SystemExit(
                f"Saved {args.dataset} with failed runs. Repeat the command to retry them."
            )
    elif args.command == "train":
        report = train(
            args.dataset,
            args.model,
            args.report,
            args.epochs,
            args.members,
            args.seed,
            args.threads,
        )
        if args.plot:
            parity_plot(args.dataset, Surrogate.read(args.model), args.plot)
        print(
            json.dumps(
                {
                    "test_mae": report["test_mae"],
                    "test_interval_coverage": report["test_interval_coverage"],
                },
                indent=2,
            )
        )
    elif args.command == "benchmark":
        run_benchmark(args)
    else:
        model = Surrogate.read(args.model)
        candidates = recommendation(
            model,
            args.frequency_ghz,
            args.input_power_dbm,
            args.supply_v,
            count=args.count,
            objective=args.objective,
            beta=args.beta,
            min_gain_db=args.min_gain_db,
            min_output_power_dbm=args.min_output_power_dbm,
        )
        confirmed = verify(model, simulator(args), candidates)
        report = {
            "dataset_id": model.metadata["dataset_id"],
            "provenance": model.metadata["provenance"],
            "objective": args.objective,
            "beta": args.beta,
            "min_gain_db": args.min_gain_db,
            "min_output_power_dbm": args.min_output_power_dbm,
            "candidates": confirmed,
        }
        atomic_json(args.output, report)
        print(f"Saved {len(confirmed)} verification attempts to {args.output}")


if __name__ == "__main__":
    main()
