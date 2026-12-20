# PA Load-Pull Dataset & Surrogate Optimisation Platform

The included run covers six frequencies from 1.8 to 2.8 GHz, ten incident power levels from −14 to 13 dBm, five supplies from 3 to 5 V, and 60 loads on a 50 Ω Smith chart. The simulator samples a Class-AB drain-current waveform, extracts its fundamental and DC terms, solves the complex output admittance, and applies a supply-dependent voltage limit. This is a generic behavioral fixture. The Keysight adapter accepts a device-specific harmonic-balance netlist.

## Reproduce

Run these commands from the workspace root.

```bash
uv sync --locked --python 3.12
uv run python -m pa_load_pull generate
uv run python -m pa_load_pull train --plot work/pa/held_out_parity.png
uv run python -m pa_load_pull verify --input-power-dbm 10 --min-output-power-dbm 17
PA_MODEL_PATH=work/pa/surrogate.pt uv run uvicorn pa_load_pull.api:app --port 8000
```

The sweep accepts `--spec` with JSON overrides for the axes, load radii, phase count and held-out sectors. The default run uses complete angular sectors for validation, interval calibration, and testing, with 12,000 training, 1,500 validation, 1,500 calibration, and 3,000 test rows. The HDF5 file stores ordered input and target columns, complex load impedance in ohms, DC power in watts, row and run IDs, split IDs, convergence flags, failure messages, and the sweep and simulator provenance. Rerunning the same sweep retries failed rows and reuses completed checkpoints.

The four-member PyTorch ensemble jointly learns gain and PAE. It derives RF output in dBm by adding input power in dBm to gain in dB, preserving their physical identity. PAE is `100 × (Pout − Pin) / Pdc`, using watts. Model selection uses the validation sector. The calibration sector scales the ensemble intervals. Held-out coverage for the nominal 90% intervals was 97.1% for gain and 96.8% for PAE on this fixture. Coverage is empirical for these sectors.

| Metric on 3,000 held-out points | MAE |
| --- | ---: |
| Gain | 0.0323 dB |
| PAE | 0.0505 percentage points |
| RF output power | 0.0323 dB |

FastAPI exposes `GET /v1/model`, `POST /v1/predict`, `POST /v1/predict-batch`, and `POST /v1/recommend`. Predictions report the modeled impedance, units, uncertainty, dataset ID, and simulator backend. Recommendations rank loads by the predicted objective plus weighted ensemble spread. Optional minimum output and gain use the lower empirical bounds. The verification command reruns the simulator at the selected loads. All eight bundled candidates converged, with 25.38% PAE and 17.57 dBm output for the top-ranked candidate.

The bundled files include the [dataset](results/behavioral_load_pull.h5), [model](results/behavioral_surrogate.pt), [metrics and baseline](results/behavioral_metrics.json), [parity plot](results/held_out_parity.png), and [verification report](results/behavioral_verification.json).

## Benchmark a design decision

```bash
uv run --locked python -m pa_load_pull benchmark --output work/pa/benchmark.json
```

This evaluates 4,096 seeded off-grid points against the behavioral simulator. It compares the PyTorch ensemble with inverse-distance interpolation over the eight nearest training samples. Off-grid gain and PAE MAE were **0.0349 dB and 0.0490 percentage points** for the ensemble, and **0.4288 dB and 0.6354 percentage points** for interpolation.

The load-selection benchmark maximizes PAE subject to **output power ≥ 17 dBm** at 27 operating conditions. Each method sees the same 2,049 candidate loads per condition. The ensemble and interpolator shortlist one load and verify it with the simulator. Direct search scores the entire pool and selects its highest-PAE feasible load. Sixteen conditions had a feasible load in the pool.

| Method | Verified cases | Simulator operating-point evaluations | Backend calls | Median time per verified case | Worst PAE gap to pool best |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch ensemble | 16 of 16 | 16 | 16 | 3.1 ms | 0.0046 percentage points |
| Inverse-distance interpolation | 16 of 16 | 16 | 16 | 7.5 ms | 1.1271 percentage points |
| Direct simulator search | 16 of 16 | 55,323 | 27 | 5.0 ms | Reference |

Totals include all 27 search conditions and exclude the separate off-grid accuracy run. The behavioral simulator batches the direct evaluations, so the operating-point savings do not translate directly into wall-clock speedup. Timings are from one Apple Silicon CPU run and include ranking and simulator verification. The [benchmark JSON](results/behavioral_benchmark.json) records the model hash, cases, failed and constraint-violating evaluations, missed feasible cases, and per-case timings. It reports a PAE gap only when every reference point converged and the selected load passed verification.

Use `--cases` with a JSON array of rows such as `[[2.45, 10, 4.25]]` in GHz, dBm, and volts to benchmark a specific set of operating conditions. `--min-output-power-dbm`, `--min-gain-db`, `--pool-power`, `--off-grid-power`, and `--verification-budget` set the constraints, sample sizes, and maximum candidate checks per condition.

## Run the IHP transistor benchmark with ngspice

The [single-stage PA testbench](ihp_pa.cir.template) uses a four-finger IHP SG13G2 `npn13G2v` SiGe HBT with the typical VBIC model at 27 °C and fixed junction temperature. The numerical tuner uses a series resistor and reactance synthesized from the requested complex load at the drive frequency. The output reference plane is after the DC-blocking capacitor. Gain and PAE use available RF input power from a 50 Ω source. Output power is the fundamental component delivered to the load, and DC power includes both bias and collector supplies. The backend checks the model card's collector-emitter voltage limit and compares power across two consecutive eight-cycle windows. It retries a simulator timestep error with up to two smaller maximum timesteps. This is a schematic-level simulation with ideal passives. [IHP HBT model documentation](https://ihp-open-pdk-docs.readthedocs.io/en/latest/contents/device_libraries/hbts.html#hbts-in-ngspice) · [ngspice documentation](https://ngspice.sourceforge.io/docs.html)

Install ngspice 47. Use `--ngspice-executable` if it is outside your path. Retrieve the pinned model files once from IHP.

```bash
mkdir -p work/pa/ihp-models
ihp_revision=e73adb4045731ddec21634146d536380057f6a26
for model_file in cornerHBT.lib sg13g2_hbt_mod.lib sg13g2_hbt_stat.lib
do
  curl -fLsS "https://raw.githubusercontent.com/IHP-GmbH/IHP-Open-PDK/${ihp_revision}/ihp-sg13g2/libs.tech/ngspice/models/${model_file}" \
    -o "work/pa/ihp-models/${model_file}" || break
done
```

The backend verifies the downloaded file hashes. The [device sweep](ihp.example.json) has 2,880 points across 2.15–2.60 GHz, −36 to −20 dBm, 1.0–1.2 V and 48 complex loads. The [decision benchmark](ihp-benchmark-cases.json) sets a −12 dBm output constraint suited to this circuit and compares the methods on 129 candidate loads per condition. Evaluation counts are operating points. Wall-clock times include any solver retries.

```bash
uv run --locked python -m pa_load_pull generate \
  --ngspice-models work/pa/ihp-models --ngspice-workers 6 \
  --dataset work/pa/ihp_load_pull.h5
uv run --locked python -m pa_load_pull train \
  --dataset work/pa/ihp_load_pull.h5 --model work/pa/ihp_surrogate.pt \
  --report work/pa/ihp_metrics.json --plot work/pa/ihp_held_out_parity.png
uv run --locked python -m pa_load_pull benchmark \
  --ngspice-models work/pa/ihp-models --ngspice-workers 6 \
  --dataset work/pa/ihp_load_pull.h5 --model work/pa/ihp_surrogate.pt \
  --cases pa_load_pull/ihp-benchmark-cases.json --min-output-power-dbm -12 \
  --off-grid-power 7 --pool-power 7 --verification-budget 3 \
  --output work/pa/ihp_benchmark.json
```

All 2,880 points converged in ngspice 47. The ensemble's MAE on 480 held-out load-sector points was **0.0449 dB gain** and **0.0678 percentage points PAE**. The final benchmark uses 512 additional independent calibration labels and a separate 512-point test set. The model weights remain fixed and the uncertainty intervals use a pooled split-conformal scale. On the independent test, gain MAE is **0.039 dB** and PAE MAE is **0.062 percentage points**. Nominal 90% intervals cover 90.4% of gain labels and 86.9% of PAE labels. PAE coverage remains below nominal. Full simulator verification is required for a design decision.

| Method | Verified feasible cases | Simulator operating-point evaluations across all 12 cases | Median time per verified case | Worst PAE gap to pool best |
| --- | ---: | ---: | ---: | ---: |
| Final calibrated PyTorch ensemble | 6 of 6 | 6 | 79.4 ms | 0.0000 percentage points |
| Inverse-distance interpolation | 6 of 6 | 6 | 80.9 ms | 3.1546 percentage points |
| Direct ngspice search | 6 of 6 | 1,548 | 2,359 ms | Reference |

The final ensemble selected the same highest-PAE feasible load as direct search in all six feasible cases, using one verified simulation per case. Timings are from one Apple Silicon run with six workers for batched ngspice solves. Across all 12 cases, online wall time was 0.49 s for the ensemble and 30.19 s for direct search. The measured 64.26 s setup cost includes the initial labels, training, independent calibration and checkpoint loading. The estimated time break-even is 26 comparable queries. A separate timestep refinement check at 2.45 GHz, −22 dBm, and 1.2 V changed fundamental load power by at most 0.032% across the matched, inductive, and capacitive examples.

[Final benchmark and reproduction](../benchmarks/rf/README.md#pa-load-pull) · [Calibrated checkpoint](../benchmarks/rf/results/pa_final_calibrated.pt) · [Final metrics](../benchmarks/rf/results/final_benchmark.json) · [Independent test parity](../benchmarks/rf/results/pa-parity.png)

[Original training and held-out dataset](results/ihp_load_pull.h5) · [Original sector-calibrated checkpoint](results/ihp_surrogate.pt) · [Held-out sector metrics](results/ihp_metrics.json) · [Held-out sector parity plot](results/ihp_held_out_parity.png) · [Sector-calibrated benchmark archive](results/ihp_benchmark.json)

## Run against Keysight ADS

1. On a supported Windows or Linux host, configure a licensed `hpeesofsim` and ADS Python with `keysight.ads.dataset` importable. Keep the licensed installation and PDK on that host. [Keysight simulator CLI and dataset output](https://edadownload.software.keysight.com/eedl/ads/2011/pdf/cktsim.pdf#page=177).
2. Export an ADS harmonic-balance netlist that runs one point. Parameterize its frequency, single-tone input drive, supply voltage, and complex load. Add measurement equations that write scalar fundamental output power in dBm and total DC power in watts to one dataset variable block. Use absolute paths for external model files because each simulator process runs in an isolated directory.
3. Replace the netlist variable values with the corresponding template fields. Set the `TopDesignName` output path to the supplied dataset path. Use the load impedance or reflection coefficient pair according to the bench. Escape a literal dollar sign as `$$`.

```text
TopDesignName="${dataset_path}"
frequency_hz=${frequency_hz}
pin_dbm=${input_power_dbm}
vdd_v=${supply_v}
load_r=${load_r_ohm}
load_x=${load_x_ohm}
```

The snippet lists substitutions for an exported testbench. The frequency alternatives are `${frequency_hz}` and `${frequency_ghz}`. Drive accepts `${input_power_dbm}` or `${input_power_w}`. A tuner driven directly by a 50 Ω reflection coefficient can use `${gamma_real}` and `${gamma_imag}`.

4. Copy [the ADS configuration example](ads.example.json) and fill in the executable, ADS Python path, exported netlist template, dataset block, and measurement columns. Set `device_model` to the PDK and model revision used in the simulation.

```bash
uv run python -m pa_load_pull generate --ads-config work/ads.json --dataset work/pa/ads_load_pull.h5
uv run python -m pa_load_pull train --dataset work/pa/ads_load_pull.h5 --model work/pa/ads_surrogate.pt --report work/pa/ads_metrics.json
uv run python -m pa_load_pull verify --ads-config work/ads.json --model work/pa/ads_surrogate.pt --output work/pa/ads_verification.json
uv run python -m pa_load_pull benchmark --ads-config work/ads.json --dataset work/pa/ads_load_pull.h5 --model work/pa/ads_surrogate.pt --output work/pa/ads_benchmark.json
```

Use `--ads-workers` to match the number of available simulator license seats. The adapter records the netlist hash, ADS version, device model, and extraction settings. The integration tests exercise the command and extraction contracts with a fixture. A licensed ADS run is pending the host and testbench.

With `--ads-config`, the benchmark defaults to 16 off-grid points and three operating conditions with 33 candidate loads each. Use device-appropriate constraints and operating conditions to expand the run. The benchmark checks the model's simulator provenance against the ADS configuration and uses separate fresh caches for accuracy, each guided method, and direct search.
