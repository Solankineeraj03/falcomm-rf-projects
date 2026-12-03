"""Generate data, train and verify the PA load-pull surrogate."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import generate, load
from .search import recommendation, verify
from .simulators import BehavioralPA, KeysightADS, atomic_json
from .surrogate import Surrogate, train
from .sweep import Sweep

WORK = Path("work/pa")


def simulator(args):
    if args.ads_config:
        return KeysightADS(args.ads_config, args.cache / "ads", args.ads_workers)
    return BehavioralPA()


def dataset_options(parser):
    parser.add_argument("--ads-config", type=Path, help="Use a licensed ADS installation")
    parser.add_argument("--ads-workers", type=int, default=1)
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
    args = parser.parse_args()

    if args.command == "generate":
        metadata = generate(
            args.dataset, Sweep.read(args.spec), simulator(args), args.cache, args.chunk_size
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
