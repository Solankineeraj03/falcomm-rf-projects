# RF design benchmark and reproducibility

This benchmark extends the two RF workflows with independent prediction tests, simulator-verified load and geometry selection, uncertainty calibration and engineering cost accounting. The results here are generated with a public IHP device model and an open-source microstrip fixture. All RF performance values are simulated. Prediction errors and host timings are measured in software. Amortization and replayed solver work are estimates from recorded measurements.

## PA load-pull

The IHP SG13G2 typical-corner four-finger SiGe HBT testbench generated 2,880 converged operating points in ngspice 47. The sweep separates complete load directions into training (1,920), validation (240), original calibration (240) and held-out test (480) groups. The four-member MLP ensemble predicts gain and power-added efficiency (PAE). Output power is derived from input power plus gain in logarithmic units.

The final checkpoint preserves the trained ensemble weights and scales its uncertainty using 512 independent off-grid calibration points. A separate independent test of 512 points uses the same sampling law and disjoint random seed. The eight-neighbor inverse-distance interpolation baseline uses only the training split. All predictions are compared against ngspice labels.

![Independent gain and PAE parity plots](results/pa-parity.png)

| Metric | Interpolation | Final MLP ensemble |
| --- | ---: | ---: |
| Gain MAE | 0.464 dB | 0.039 dB |
| PAE MAE | 0.291 percentage points | 0.062 percentage points |
| Gain R² | 94.01% | 99.96% |
| PAE R² | 90.06% | 99.64% |

R² is explained variance. The final model's mean relative error in linear power gain is 0.90%. The nominal 90% marginal intervals have empirical coverage of 90.4% for gain and 86.9% for PAE, with mean full widths of 0.185 dB and 0.238 percentage points. The split-conformal coverage guarantee assumes exchangeable calibration and future test examples. These are single-corner, in-domain results. The PAE coverage estimate is below nominal and simulator verification decides whether a selected load is accepted.

### Verified decision and cost

Every method receives the same 12 operating conditions and 129 candidate loads per condition. The objective maximizes PAE subject to fundamental output power of at least −12 dBm. The reference exhaustively evaluates every candidate in ngspice. The model and interpolation use a budget of three verification attempts per condition.

| Method | Verified feasible cases | Simulator points (all 12 cases) | Median time per verified case | Total online time | Worst PAE gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final MLP ensemble | 6/6 | 6 | 79.4 ms | 0.49 s | 0.00 pp |
| Interpolation | 6/6 | 6 | 80.9 ms | 0.49 s | 3.15 pp |
| Direct ngspice | 6/6 | 1,548 | 2.36 s | 30.19 s | Reference |

The final ensemble matched the finite-pool reference in all six feasible cases. It achieved a 62.2× online speedup over exhaustive search on the measured Apple Silicon CPU host with six ngspice workers. The reusable setup cost is 64.26 s (51.80 s initial labels, 3.44 s training, 9.02 s independent calibration and 0.0075 s checkpoint loading). Separate test labels are evaluation overhead. Using the same mix of queries with no cross-query caching, estimated break-even is 26 queries by wall time and 27 by simulator-point count. Changing the device or operating domain can require a new model and calibration.

![Estimated lifecycle cost from measured times](results/pa-lifecycle.png)

Evidence: [final report](results/final_benchmark.json), [final checkpoint](results/pa_final_calibrated.pt), [calibration and test labels](results/pa_uncertainty_points.npz), [full candidate reference pool](results/pa_run/reference_pool.npz), [calibration methodology](results/pa_uncertainty.json), [initial setup measurement](results/pa_run/cost.json), and [training data](../../pa_load_pull/results/ihp_load_pull.h5).

## EM matching

The stepped microstrip transformer is a two-parameter GDS geometry. The analytic transmission-line model estimates the complex S matrix. A residual Gaussian process learns the difference between the prior and full-wave openEMS S matrices. Loaded return loss is computed from the complex response using the specified termination at port 2.

The test contains 21 held-out coarse geometries evaluated over 27 predeclared specifications. The specifications combine center frequencies of 2.10, 2.44 and 2.78 GHz, a 0.20 GHz band, loads with 20, 25 or 35 Ω resistance and −10, 0 or 10 Ω reactance, and an 18 dB minimum return-loss threshold. The 567 predictions share 21 underlying S matrices, so they are correlated rather than 567 independent solver runs.

![Held-out return-loss parity plot](results/em-parity.png)

| Metric | Transmission-line prior | Residual GP |
| --- | ---: | ---: |
| Worst-band return-loss MAE | 0.805 dB | 0.240 dB |
| Worst-band reflection magnitude mean relative error | 9.03% | 2.76% |
| Threshold classification accuracy | 96.47% | 98.94% |
| False passes | 14 | 4 |

For decision verification, all 25 geometries were solved on the 0.42 mm mesh with two independent port excitations, allowing comparison against a complete fine-grid reference. The campaign took 163.6 s elapsed wall time with 404.3 s summed FDTD engine time. Eighteen of the 27 specifications were feasible on this finite grid.

| Search policy | Verified targets | Coarse + fine calls | Estimated engine work | Mean fine-grid gap among verified targets |
| --- | ---: | ---: | ---: | ---: |
| Complete fine-grid oracle | 18/18 | 675 | 181.9 min | 0 dB |
| Fixed early stop | 15/18 | 287 | 40.6 min | 3.280 dB |
| Physics-prior ranking | 18/18 | 180 | 26.6 min | 0.323 dB |
| Residual GP | 18/18 | 241 | 34.7 min | 0.147 dB |

The GP attained a 54.5% smaller mean fine-grid gap than physics-prior ranking, which had the lowest evaluated solver cost among the guided methods. Each guided policy receives a budget of 16 total coarse and fine evaluations per target. The work estimates charge recorded per-geometry engine durations for each logical evaluation without cross-target cache credit. The complete grid's 675 calls are a hypothetical independent computation for each target. Actual fine-grid generation was performed once and reused for the replay. For the original 25 Ω termination, the verified 9.00 × 3.15 mm layout provides 24.67 dB minimum return loss over 2.34–2.54 GHz, exceeding the 18 dB target by 6.67 dB. The independent lossless ngspice circuit prediction is 21.91 dB. The fixture has ideal conductors and modeled dielectric loss. Foundry process, circuit extraction, fabricated hardware and modulated PA performance require separate validation.

Evidence: [coarse prediction and timing report](results/em_cost_and_retargeting.json), [complete fine-mesh campaign](results/em_fine_validation.json), [verified search replay](results/em_verified_replay.json), [raw Touchstone, manifests and solver logs](results/em_solve_evidence.zip), [prediction arrays](results/final_predictions.npz), and [physical GDS](../../em_matching/results/recommended.gds).

## Reproduce the archived evidence

From the repository root, install the locked Python environment and unpack the solver evidence (the two folders contain exact archived run IDs, Touchstone files, manifests and solver logs).

```bash
uv sync --locked --python 3.12
mkdir -p work/rf-benchmarks
unzip -n benchmarks/rf/results/em_solve_evidence.zip -d work/rf-benchmarks
uv run --locked python -m benchmarks.rf.final_benchmark --replay
uv run --locked python -m benchmarks.rf.em_cost_and_retargeting
uv run --locked python -m benchmarks.rf.em_verified_replay
```

These commands recompute the PA predictions and finite-pool search, EM coarse model comparison and fine-verified search from the checked-in simulation data. They write regenerated reports to `work/rf-benchmarks/`. PA replay omits latency and solver-launch timing, since it uses stored labels. EM replay preserves the original timing evidence and reconstructs the logical engine work. They require neither a GPU nor a simulator installation. The measured wall times in the published reports are the actual archived run timings. The `--help` option on every module lists configurable paths.

## Re-run the simulator experiments

For fresh PA labels and measured timings, install ngspice 47 and download the three pinned IHP model files as described in [the PA instructions](../../pa_load_pull/README.md#run-the-ihp-transistor-benchmark-with-ngspice). Start with a new output directory for the cold cost run. The commands below assume `ngspice` is on `PATH`. All four PA commands accept `--ngspice /path/to/ngspice` and `--models /path/to/ihp-models`.

```bash
uv run --locked python -m benchmarks.rf.pa_cost
uv run --locked python -m benchmarks.rf.pa_reference_pool
uv run --locked python -m benchmarks.rf.pa_uncertainty \
  --candidate-pool work/rf-benchmarks/pa_run/reference_pool.npz
uv run --locked python -m benchmarks.rf.final_benchmark \
  --inputs work/rf-benchmarks
```

Run the archived evidence commands first so the fresh final benchmark also has the EM retargeting report. The PA cost experiment regenerates and trains the original sweep. The independent calibration and final decision benchmark use the archived fixed-model weights, as in the published experiment. Timing may vary with hardware, simulator builds and parallelism. Model and dataset hashes and simulator provenance are recorded in the reports.

For fresh full-wave verification, build the repository's openEMS Docker image and run all 25 fine-grid geometries in a clean cache. No prior fine-mesh data are reused in the new timing run.

```bash
docker build -f em_matching/Dockerfile -t falcomm-openems:bookworm .
uv run --locked python -m benchmarks.rf.em_fine_validation
uv run --locked python -m benchmarks.rf.em_verified_replay \
  --inputs work/rf-benchmarks \
  --fine-cache work/rf-benchmarks/fresh-fine
```

The fine campaign compares the current solver image against the archived reference geometry at both mesh resolutions. The verified search uses the fresh fine data together with the published coarse S matrices. The Docker image ID and numerical spot checks are recorded, so differences in rebuilt solver environments remain visible.
