# RF Design Projects

Two reproducible implementations of the selected resume projects. Both ran on CPU on an Apple Silicon Mac. The PA example uses a generic Class-AB behavioral simulator. The matching-network benchmark uses two-port full-wave openEMS simulations.

| Project | Resume target | Local result |
| --- | --- | --- |
| PA load-pull | 18,000 operating points, 0.6 dB gain MAE, 2.1 percentage-point PAE MAE | 18,000 converged behavioral points, 0.032 dB gain MAE, 0.050 percentage-point PAE MAE on 3,000 held-out points |
| EM matching | 35% fewer EM evaluations at the same return-loss target | 6 versus 26 evaluations for the exhaustive grid, 76.9% fewer. An early-stop grid needed 4. All methods verified 24.68 dB worst-case return loss against an 18 dB target from 2.34 to 2.54 GHz. |

## Start

```bash
uv sync --locked --python 3.12
uv run uvicorn pa_load_pull.api:app --host 127.0.0.1 --port 8000
```

Open [the PA explorer](http://127.0.0.1:8000/docs) for predictions and load recommendations. The API loads the bundled trained model.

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
- [GitHub Actions](.github/workflows/validation.yml) runs the Python checks and a two-excitation openEMS solve.

An ADS-backed PA benchmark requires a licensed ADS installation on a supported Windows or Linux host, a parameterized harmonic-balance testbench, and its PA device model or PDK. Recreating the original EM benchmark specifically requires its board stack-up, layouts or geometry bounds, reference planes, return-loss specification, and fixed-grid protocol. [Keysight platform support](https://docs.keysight.com/spaces/flyingpdf/pdfpageexport.action?pageId=7166881).
