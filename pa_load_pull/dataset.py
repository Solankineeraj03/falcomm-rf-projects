"""Versioned HDF5 dataset with recovery for interrupted simulation sweeps."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

import h5py
import numpy as np

from .simulators import atomic_json
from .sweep import (
    INPUTS,
    SPLITS,
    TARGETS,
    Sweep,
    dbm_to_w,
    fingerprint,
    impedance,
    in_domain,
    sweep_id,
)


class Simulator(Protocol):
    provenance: dict

    def run(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]: ...


def evaluate(
    simulator: Simulator,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    pout, pdc, errors = simulator.run(points)
    if pout.shape != (len(points),) or pdc.shape != pout.shape or len(errors) != len(points):
        raise ValueError("Simulator returned a different number of operating points")
    gain = pout - points[:, 1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pae = 100 * (dbm_to_w(pout) - dbm_to_w(points[:, 1])) / pdc
    targets = np.column_stack((gain, pae, pout))
    good = np.isfinite(targets).all(axis=1) & np.isfinite(pdc) & (pdc > 0)
    good &= (pae <= 100.001) & np.asarray([not error for error in errors])
    for index in np.flatnonzero(~good):
        errors[index] = errors[index] or "Invalid RF output, DC power or energy balance"
    targets[~good] = np.nan
    return targets, np.where(good, pdc, np.nan), errors


def atomic_hdf5(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with h5py.File(temp_path, "w") as file:
            writer(file)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def generate(
    path: Path, spec: Sweep, simulator: Simulator, cache: Path, chunk_size: int = 256
) -> dict:
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive")
    points, sectors, splits = spec.points()
    dataset_id = sweep_id(spec, simulator.provenance)
    chunks = cache / dataset_id
    targets = np.full((len(points), len(TARGETS)), np.nan)
    dc_power = np.full(len(points), np.nan)
    errors = [""] * len(points)
    run_ids = []
    for start in range(0, len(points), chunk_size):
        stop = min(start + chunk_size, len(points))
        run_id = fingerprint([dataset_id, start, stop])
        run_ids.extend([run_id] * (stop - start))
        run = chunks / f"{start:06d}-{stop:06d}.json"
        if run.is_file():
            record = json.loads(run.read_text(encoding="utf-8"))
        else:
            record = {"run_id": run_id, "rows": [[None, None, "Pending"]] * (stop - start)}
        rows = record["rows"]
        if record["run_id"] != run_id or len(rows) != stop - start:
            raise ValueError(f"Invalid checkpoint {run}")
        pending = [index for index, (_, _, error) in enumerate(rows) if error]
        if pending:
            values, power, messages = evaluate(simulator, points[start + np.asarray(pending)])
            for index, value, pdc, message in zip(pending, values, power, messages, strict=True):
                rows[index] = [None, None, message] if message else [value.tolist(), pdc, ""]
            atomic_json(run, record)
        for offset, (value, pdc, error) in enumerate(rows, start):
            errors[offset] = error
            if not error:
                targets[offset] = value
                dc_power[offset] = pdc

    converged = np.array([not error for error in errors])
    meta = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "inputs": list(INPUTS),
        "targets": list(TARGETS),
        "split_labels": list(SPLITS),
        "sweep": asdict(spec),
        "domain": spec.domain,
        "provenance": simulator.provenance,
        "rows": len(points),
        "converged_rows": int(converged.sum()),
        "split_counts": {
            name: int(((splits == i) & converged).sum()) for i, name in enumerate(SPLITS)
        },
    }

    def write(file):
        file.attrs["metadata_json"] = json.dumps(meta)
        for key, values in {
            "inputs": points,
            "load_impedance_ohm": impedance(points[:, 3] + 1j * points[:, 4]),
            "targets": targets,
            "dc_power_w": dc_power,
            "point_id": np.arange(len(points), dtype=np.uint32),
            "split": splits,
            "load_sector": sectors,
            "converged": converged,
            "run_id": np.asarray(run_ids, dtype="S64"),
        }.items():
            file.create_dataset(key, data=values, compression="gzip", shuffle=True)
        file.create_dataset("error", data=errors, dtype=h5py.string_dtype("utf-8"))

    atomic_hdf5(path, write)
    return meta


def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with h5py.File(path, "r") as file:
        meta = json.loads(file.attrs["metadata_json"])
        if (
            meta["schema_version"] != 1
            or meta["inputs"] != list(INPUTS)
            or meta["targets"] != list(TARGETS)
        ):
            raise ValueError("Unknown load-pull dataset schema")
        x, y = file["inputs"][:], file["targets"][:]
        split, sector, converged = file["split"][:], file["load_sector"][:], file["converged"][:]
    if (
        x.shape != (meta["rows"], len(INPUTS))
        or y.shape != (len(x), len(TARGETS))
        or any(column.shape != (len(x),) for column in (split, sector, converged))
        or converged.dtype != np.dtype(bool)
        or not in_domain(x, meta["domain"]).all()
        or not np.isin(split, range(len(SPLITS))).all()
    ):
        raise ValueError("Invalid operating points or split data")
    if not np.isfinite(y[converged]).all():
        raise ValueError("Converged rows must have finite targets")
    spec = Sweep(**meta["sweep"])
    angles = np.rint(np.angle(x[:, 3] + 1j * x[:, 4]) * spec.phase_count / (2 * np.pi))
    if not np.array_equal(angles.astype(int) % spec.phase_count, sector):
        raise ValueError("Load-sector IDs do not match their reflection phases")
    for i, label in enumerate(SPLITS[1:], 1):
        if not np.array_equal(np.isin(sector, getattr(spec, f"{label}_sectors")), split == i):
            raise ValueError("Load regions must remain disjoint across dataset partitions")
    if not np.allclose(y[converged, 0] + x[converged, 1], y[converged, 2], atol=1e-8, rtol=0):
        raise ValueError("Gain, RF input power and RF output power have inconsistent units")
    return x[converged], y[converged], split[converged], meta
