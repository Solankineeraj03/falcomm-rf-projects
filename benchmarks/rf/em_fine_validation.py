"""Cold fine-mesh validation of the fixed 25-geometry retargeting experiment."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np

from em_matching.geometry import Geometry
from em_matching.matching import Target, worst_return_loss
from em_matching.simulation import OpenEMS
from em_matching.touchstone import read_touchstone

from .paths import ARCHIVE, ROOT, WORK

ENGINE_TIME = re.compile(r"Time for (\d+) iterations with ([\d.]+) cells\s*:\s*([\d.]+) sec")


def key(geometry):
    return geometry.length_mm, geometry.width_mm


def run_one(solver, geometry, mesh):
    start = time.perf_counter()
    solved = solver.run(geometry, mesh)
    elapsed = time.perf_counter() - start
    log = solved.path.with_name("solver.log").read_text(errors="replace")
    entries = ENGINE_TIME.findall(log)
    if len(entries) != 2:
        raise ValueError(f"Expected two port runs for {geometry}; got {len(entries)}")
    record = {
        "geometry": asdict(geometry),
        "mesh_mm": mesh,
        "run_id": solved.metadata["run_id"],
        "engine_seconds": sum(float(seconds) for _, _, seconds in entries),
        "wall_seconds_this_call": elapsed,
        "max_singular_value": solved.metadata["max_singular_value"],
        "max_reciprocity_error": solved.metadata["max_reciprocity_error"],
    }
    return solved.network, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE / "em_cost_and_retargeting.json")
    parser.add_argument("--output", type=Path, default=WORK / "em_fine_validation.json")
    parser.add_argument("--cache", type=Path, default=WORK / "fresh-fine")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--image", default="falcomm-openems:bookworm")
    args = parser.parse_args()
    if args.cache.exists() and any(args.cache.iterdir()):
        raise ValueError("Use an empty cache for a cold fine-grid timing run")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.input.read_text())
    retargeting = source["coarse_retargeting"]
    pool = [Geometry(**row) for row in retargeting["protocol"]["pool"]]
    old_provenance = json.loads(
        (ROOT / "em_matching/results/recommended_provenance.json").read_text()
    )
    solver = OpenEMS(args.cache, image=args.image, threads=old_provenance["request"]["threads"])
    output = {
        "protocol": {
            "mesh_mm": 0.42,
            "workers": args.workers,
            "candidate_count": len(pool),
            "scope": "New fine-grid simulations for every geometry. Recheck the first choice from the predeclared coarse replay, without fallback. Fine oracle is the best return loss among all converged fine geometries; failure leaves the oracle incomplete.",
        },
        "backend": solver.backend,
        "archived_backend": old_provenance["backend"],
        "backend_identical": solver.backend == old_provenance["backend"],
        "records": [],
    }
    print("Fine-grid image:", solver.backend, flush=True)
    # Compare the current solver image against the original archived pass case at both mesh levels.
    spot = Geometry(9.0, 3.15)
    target = Target()
    coarse_net, coarse_record = run_one(solver, spot, 0.64)
    with h5py.File(ROOT / "em_matching/results/sparameters.h5") as data:
        mask = np.isclose(data["mesh_mm"][:], 0.64) & np.all(
            np.isclose(data["geometry_mm"][:], [[9.0, 3.15]]), axis=1
        )
        assert int(mask.sum()) == 1
        archived_coarse = data["s"][:][mask][0]
    archived_fine = read_touchstone(ROOT / "em_matching/results/recommended.s2p")
    output["coarse_spot_check"] = {
        **coarse_record,
        "max_complex_s_delta": float(np.max(np.abs(coarse_net.s - archived_coarse))),
        "new_return_loss_db": worst_return_loss(coarse_net, target),
    }
    print("Coarse spot:", output["coarse_spot_check"], flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    networks = {}
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_one, solver, geometry, 0.42): geometry for geometry in pool}
        for future in as_completed(futures):
            geometry = futures[future]
            try:
                network, record = future.result()
                networks[key(geometry)] = network
                output["records"].append(record)
                print(
                    f"Fine {len(output['records'])}/{len(pool)}: {geometry} {record['engine_seconds']:.2f}s",
                    flush=True,
                )
            except Exception as error:
                output["records"].append({"geometry": asdict(geometry), "error": str(error)})
                print(f"Fine {geometry}: {error}", flush=True)
            args.output.write_text(json.dumps(output, indent=2) + "\n")
    output["fine_campaign_wall_seconds"] = time.perf_counter() - start
    output["fine_valid_geometries"] = len(networks)
    output["fine_total_engine_seconds"] = sum(
        row.get("engine_seconds", 0) for row in output["records"]
    )
    if key(spot) in networks:
        current = networks[key(spot)]
        output["fine_spot_check"] = {
            "max_complex_s_delta": float(np.max(np.abs(current.s - archived_fine.s))),
            "new_return_loss_db": worst_return_loss(current, target),
            "archived_return_loss_db": worst_return_loss(archived_fine, target),
        }
    cases = []
    methods = list(retargeting["methods"])
    for case in retargeting["cases"]:
        target = Target(**case["target"])
        rl = {g: worst_return_loss(network, target) for g, network in networks.items()}
        best = max(rl.values()) if rl else None
        row = {
            "target": case["target"],
            "fine_best_rl_db": best,
            "fine_feasible": best is not None and best >= target.return_loss_db,
            "methods": {},
        }
        for method in methods:
            selected = case["methods"][method]["selected_geometry"]
            chosen = rl.get(key(Geometry(**selected))) if selected is not None else None
            row["methods"][method] = {
                "selected_geometry": selected,
                "coarse_screening_met": case["methods"][method]["screening_met"],
                "fine_rl_db": chosen,
                "fine_pass": chosen is not None and chosen >= target.return_loss_db,
                "fine_gap_to_best_db": best - chosen
                if chosen is not None and best is not None
                else None,
            }
        cases.append(row)
    output["cases"] = cases
    output["fine_feasible_cases"] = sum(c["fine_feasible"] for c in cases)
    output["method_summary"] = {}
    for method in methods:
        rows = [c["methods"][method] for c in cases]
        passing = [r for r in rows if r["fine_pass"]]
        output["method_summary"][method] = {
            "coarse_passes": sum(r["coarse_screening_met"] for r in rows),
            "fine_confirmed": len(passing),
            "unresolved_fine_candidates": sum(
                r["coarse_screening_met"] and r["fine_rl_db"] is None for r in rows
            ),
            "mean_fine_gap_db_among_confirmed": float(
                np.mean([r["fine_gap_to_best_db"] for r in passing])
            )
            if passing
            else None,
        }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: output[k]
                for k in [
                    "fine_valid_geometries",
                    "fine_campaign_wall_seconds",
                    "fine_total_engine_seconds",
                    "fine_feasible_cases",
                    "method_summary",
                ]
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
