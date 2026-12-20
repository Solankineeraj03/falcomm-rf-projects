# RF Design Projects

Two reproducible RF design workflows developed and evaluated on CPU. The PA workflow includes a transistor-level IHP SG13G2 load-pull benchmark using ngspice 47. The EM workflow uses physical GDS layouts, a transmission-line prior and a Gaussian-process residual model with full-wave openEMS verification.

## Final benchmark results

| Project | Prediction evidence | Verified engineering outcome |
| --- | --- | --- |
| PA load-pull | 0.039 dB gain MAE, 0.062 percentage-point PAE MAE, 99.96% gain R² and 99.64% PAE R² on 512 independent transistor-level simulation points | Found the reference-optimal feasible load in all 6 feasible cases using 6 vs 1,548 ngspice points across 12 conditions. Online wall time was 0.49 vs 30.19 s (62.2× speedup). |
| EM matching | 0.240 dB worst-band return-loss MAE and 98.94% target classification accuracy for 567 predictions from 21 held-out geometries and 27 targets | Verified all 18 feasible specifications on the complete fine-grid reference. The GP reduced the mean gap to the fine-grid optimum by 54.5% compared with physics-only ranking, with higher solver cost (241 vs 180 evaluations). |

The final PA setup cost was 64.26 s for data generation, training, independent calibration and model loading. The estimated break-even is 26 comparable queries by wall time. The EM reference campaign validated 25 fine-mesh geometries in 163.6 s wall time. Results use simulated RF labels, measured software errors and timings, and explicitly scoped cost estimates. The PA example uses a single typical device corner. The EM example uses one microstrip fixture family.

[Final benchmark methodology, reproduction commands and raw evidence](benchmarks/rf/README.md) · [PA parity](benchmarks/rf/results/pa-parity.png) · [PA lifecycle cost](benchmarks/rf/results/pa-lifecycle.png) · [EM parity](benchmarks/rf/results/em-parity.png)

## Start

```bash
uv sync --locked --python 3.12
uv run uvicorn pa_load_pull.api:app --host 127.0.0.1 --port 8000
```

Open [the PA explorer](http://127.0.0.1:8000/docs) for predictions and load recommendations. The default API uses the original behavioral model. To explore the final calibrated IHP transistor-level model, set `PA_MODEL_PATH=benchmarks/rf/results/pa_final_calibrated.pt` before launching the API.

```bash
docker build -f em_matching/Dockerfile -t falcomm-openems:bookworm .
uv run python -m em_matching benchmark
FALCOMM_RUN_OPENEMS_TEST=1 uv run pytest -q
```

The EM commands also accept a Python interpreter with native openEMS and CSXCAD bindings. Python, KLayout's headless Python package, and the learning libraries are installed by `uv`.

## Projects and evidence

- [PA workflow, HDF5 schema, and ADS connection instructions](pa_load_pull/README.md). [Metrics](pa_load_pull/results/behavioral_metrics.json), [held-out plot](pa_load_pull/results/held_out_parity.png), and [eight simulator-verified loads](pa_load_pull/results/behavioral_verification.json).
- [PA model architecture](pa_load_pull/pa-surrogate-architecture.png) and [reproducible load-selection benchmark](pa_load_pull/README.md#benchmark-a-design-decision). The [IHP/ngspice transistor-level run](pa_load_pull/README.md#run-the-ihp-transistor-benchmark-with-ngspice) includes its own dataset, trained model, and benchmark results.
- [EM workflow, fixture, and nonlinear validation requirements](em_matching/README.md). [Benchmark](em_matching/results/benchmark.json), [return-loss plot](em_matching/results/return_loss.png), [KLayout GDS](em_matching/results/recommended.gds), and [Touchstone](em_matching/results/recommended.s2p).
- [EM matching model architecture](em_matching/em-matching-architecture.png).
- [Open-source RF/EDA workflow](em_matching/README.md#open-source-rfeda-workflow). Generate GDS with GDSFactory, recover and verify the fixture with KLayout, then run ngspice and openEMS from the same file. [Research](em_matching/OPEN_EDA_RESEARCH.md) · [Cross-solver results](em_matching/results/open_eda/comparison.json).
- [openEMS scalar port impedance bug report](https://github.com/thliebig/openEMS/issues/260) and [proposed regression fix](https://github.com/thliebig/openEMS/pull/261).
- [GitHub Actions](.github/workflows/validation.yml) runs the Python checks and a two-excitation openEMS solve.

An ADS-backed PA benchmark requires a licensed ADS installation on a supported Windows or Linux host, a parameterized harmonic-balance testbench, and its PA device model or PDK. Recreating the original EM benchmark specifically requires its board stack-up, layouts or geometry bounds, reference planes, return-loss specification, and fixed-grid protocol. [Keysight platform support](https://docs.keysight.com/spaces/flyingpdf/pdfpageexport.action?pageId=7166881).
