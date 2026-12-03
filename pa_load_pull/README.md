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
```

Use `--ads-workers` to match the number of available simulator license seats. The adapter records the netlist hash, ADS version, device model, and extraction settings. The integration tests exercise the command and extraction contracts with a fixture. A licensed ADS run is pending the host and testbench.
