"""Publish the verified EM dataset, layouts and result plots."""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from .design import Search
from .geometry import Geometry, export_gds
from .matching import Target, loaded_reflection, return_loss


def archive(output: Path, searches: list[Search]) -> None:
    solves = {solve.metadata["run_id"]: solve for search in searches for solve in search.solves}
    if not solves:
        return
    rows = list(solves.values())
    requests = [row.metadata["request"] for row in rows]
    geometry = [[r["geometry"]["length_mm"], r["geometry"]["width_mm"]] for r in requests]
    with h5py.File(output / "sparameters.h5", "w") as file:
        file.attrs["schema_version"] = 1
        file.attrs["geometry_columns"] = ["length_mm", "width_mm"]
        file.attrs["matrix_order"] = "sample, frequency, destination port, source port"
        file.create_dataset("geometry_mm", data=geometry)
        file.create_dataset("mesh_mm", data=[r["mesh_mm"] for r in requests])
        file.create_dataset("frequency_hz", data=rows[0].network.frequency_hz)
        file.create_dataset("z0_ohm", data=[row.network.z0_ohm for row in rows])
        file.create_dataset("s", data=np.stack([row.network.s for row in rows]), compression="gzip")
        file.create_dataset("run_id", data=np.asarray(list(solves), dtype="S64"))
        file.create_dataset(
            "provenance_json",
            data=[json.dumps(row.metadata) for row in rows],
            dtype=h5py.string_dtype("utf-8"),
        )


def save_design(output: Path, search: Search, stem: str) -> None:
    if search.selected is None:
        return
    output.mkdir(parents=True, exist_ok=True)
    result = search.selected
    shutil.copyfile(result.path, output / f"{stem}.s2p")
    export_gds(Geometry(**result.metadata["request"]["geometry"]), output / f"{stem}.gds")
    (output / f"{stem}_provenance.json").write_text(
        json.dumps(result.metadata, indent=2) + "\n",
        encoding="utf-8",
    )


def plot(output: Path, target: Target, proposed: Search, baseline: Search | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    same_design = (
        proposed.selected is not None
        and baseline is not None
        and baseline.selected is not None
        and proposed.selected.metadata["run_id"] == baseline.selected.metadata["run_id"]
    )
    name = "Both searches" if same_design else "Surrogate + openEMS"
    series = [(name, proposed, "#087d93")]
    if baseline and not same_design:
        series.append(("Fixed grid + openEMS", baseline, "#9c4e1d"))
    for name, result, color in series:
        if result.selected:
            network = result.selected.network
            reflection = loaded_reflection(network.s, target)
            ax.plot(network.frequency_hz / 1e9, return_loss(reflection), color=color, label=name)
    ax.axvspan(target.low_ghz, target.high_ghz, color="#dceff3", alpha=0.55, label="Target band")
    ax.hlines(
        target.return_loss_db,
        target.low_ghz,
        target.high_ghz,
        color="#313a48",
        linestyles="dashed",
        label=f"{target.return_loss_db:g} dB target",
    )
    ax.set(
        xlabel="Frequency (GHz)",
        ylabel="Input return loss (dB)",
        title=f"Fine-mesh openEMS validation, load {target.load_r_ohm:g}{target.load_x_ohm:+g}j Ω",
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="best", frameon=False)
    fig.savefig(output / "return_loss.png", dpi=180)
    plt.close(fig)
