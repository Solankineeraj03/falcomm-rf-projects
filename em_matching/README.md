# EM-Aware Matching Network Design Assistant

The fixture is a stepped-width microstrip transformer with two nominal 50 Ω launches. The 0.8 mm substrate model uses relative permittivity 3.66 and loss tangent 0.0037 at 2.45 GHz. The FDTD model uses perfect-electric-conductor traces and ground, a dielectric with constant conductivity, and two microstrip measurement planes. KLayout writes the same top-metal geometry and reference-plane locations to GDS. [openEMS microstrip port example](https://docs.openems.de/en/stable/python/openEMS/Tutorials/MSL_NotchFilter.html), [KLayout geometry API](https://www.klayout.org/klayout-pypi/overview/layout/).

## Reproduce

```bash
uv sync --locked --python 3.12
docker build -f em_matching/Dockerfile -t falcomm-openems:bookworm .
uv run python -m em_matching benchmark
uv run python -m em_matching design --out work/em/design
uv run python -m em_matching check em_matching/results/recommended.s2p
```

`design` returns one verified layout within the simulation budget. `benchmark` also runs both fixed-grid policies. Use `--target` with a JSON file like [target.example.json](target.example.json) for the frequency band, minimum return loss, and complex load. The command accepts `--lengths`, `--widths`, `--frequency-grid LOW_GHZ HIGH_GHZ POINTS`, `--budget`, and `--warmup`. Add `--native-python` with an interpreter containing openEMS and CSXCAD to run outside Docker.

```bash
uv run python -m em_matching solve --length-mm 9 --width-mm 3.15
uv run python -m em_matching layout --length-mm 9 --width-mm 3.15 work/em/transformer.gds
uv run python -m em_matching check em_matching/results/recommended.s2p --target em_matching/target.example.json
```

GDS layers 1/0, 2/0, 10/0, and 20/0 carry the traces, ground, board outline, and port labels respectively. The cached solver outputs include the OpenEMS log, input request, complex Touchstone data, and provenance. The HDF5 output contains every accepted unique geometry and mesh, the common frequency grid, port references, and complex `S[geometry, frequency, destination, source]`.

## Validation and comparison

The final retargeting benchmark tests 27 band and complex-load specifications on the same 25-geometry design family. Four coarse geometries are used for GP training and 21 are held out for prediction evaluation. The complete 25-geometry fine-mesh campaign provides a finite-grid reference for design decisions.

| Held-out prediction metric (567 correlated geometry-target pairs) | Transmission-line prior | Residual GP |
| --- | ---: | ---: |
| Worst-band return-loss MAE | 0.805 dB | 0.240 dB |
| Worst-band reflection magnitude mean relative error | 9.03% | 2.76% |
| 18 dB threshold classification accuracy | 96.47% | 98.94% |
| False passes | 14 | 4 |

| Verified search policy (18 feasible of 27 targets) | Verified targets | Coarse + fine evaluations | Mean gap to fine-grid optimum |
| --- | ---: | ---: | ---: |
| Fixed-grid early stop | 15/18 | 287 | 3.280 dB |
| Physics-only ranking | 18/18 | 180 | 0.323 dB |
| Residual GP | 18/18 | 241 | 0.147 dB |

The full fine-grid campaign took 163.6 s wall time and 404.3 s summed FDTD engine time. The residual GP reduced the mean gap to the finite fine-grid optimum by 54.5% versus physics-only ranking. The physics prior required fewer simulations. Each guided policy had the same 16-evaluation budget per target, and false predicted passes were subject to independent fine-mesh verification. [Final benchmark and reproduction](../benchmarks/rf/README.md#em-matching) · [Fine-grid report](../benchmarks/rf/results/em_fine_validation.json) · [Verified search replay](../benchmarks/rf/results/em_verified_replay.json).

Each evaluation excites both ports in independent time-domain runs. Before training, the pipeline parses the Touchstone data, requires the complete frequency grid and 50 Ω references, and checks reciprocity with `max |S21 − S12|` and passivity with the maximum singular value of the two-port matrix. The S-parameters are archived directly from the solver. Screening allows a 0.045 singular-value tolerance on the 0.64 mm mesh. Fine validation uses a 0.42 mm mesh and a 0.025 tolerance. The recommended design's maximum singular value was 1.0081 and its maximum reciprocity error was 0.0012. The reader handles two-port Touchstone 1.0 and full-matrix 2.0 in RI, MA, and DB formats. [IBIS Touchstone specification](https://www.ibis.org/touchstone_ver2.0/).

A scikit-learn Gaussian process learns complex S-parameter residuals around a microstrip transmission-line model. The search warms up with four geometry evaluations, ranks candidates using predicted loaded return loss and model uncertainty, then verifies a passing candidate on the finer mesh. It evaluates the worst input return loss across the band with the specified termination attached at port 2.

| Method | openEMS evaluations | Worst return loss across 2.34–2.54 GHz into 25 Ω |
| --- | ---: | ---: |
| Exhaustive 5 × 5 fixed grid and fine verification | 26 | 24.68 dB |
| Same fixed grid with first verified match stopping | 4 | 24.68 dB |
| Residual surrogate including warm-up and fine verification | 6 | 24.68 dB |

One evaluation is one geometry at one mesh, with two port excitations. The surrogate used 76.9% fewer evaluations than the exhaustive grid. Early stopping was faster on this fixture because the passing design occurred in the first length row. The benchmark logs both comparisons and includes the warm-up and mesh verification in its counts. The selected transformer is 9.00 mm long and 3.15 mm wide.

[Benchmark and per-attempt results](results/benchmark.json), [return-loss plot](results/return_loss.png), [verified GDS](results/recommended.gds), [Touchstone](results/recommended.s2p), and [complex dataset](results/sparameters.h5).

## Open-source RF/EDA workflow

GDSFactory generates the same transformer with typed RF electrical ports at the simulation reference planes. KLayout reads the exported GDS, recovers the transformer dimensions, and verifies the copper, ground, outline, and two port labels against the fixture contract. The importer supports this symmetric stepped microstrip family and uses its shared dielectric stack. The validation checks geometry on the GDS database grid. [Tool comparison and sources](OPEN_EDA_RESEARCH.md)

Use Python 3.12 and run these commands from the workspace root.

```bash
uv sync --locked --python 3.12
docker build -f em_matching/Dockerfile -t falcomm-openems:bookworm .
docker build -f em_matching/Dockerfile.ngspice -t falcomm-ngspice:bookworm .
uv run --locked --with gdsfactory==9.51.0 python -m em_matching layout \
  --backend gdsfactory --length-mm 9 --width-mm 3.15 work/transformer.gds
uv run --locked python -m em_matching inspect-layout work/transformer.gds
uv run --locked python -m em_matching compare-solvers work/transformer.gds \
  --ngspice-image falcomm-ngspice:bookworm --out work/open-eda
```

The comparison uses the two 50 Ω reference planes from the fixture and 71 frequencies from 1.8 to 3.2 GHz. ngspice solves a three-section lossless transmission-line model. An independent ABCD cascade verifies all four complex S-parameters. openEMS calculates the full-wave response with the stepped copper shape, lossy dielectric and a 0.42 mm mesh. Use `solve --gds work/transformer.gds` to run the full-wave stage by itself.

The 9.00 × 3.15 mm transformer reached **21.91 dB** minimum return loss in ngspice and **24.67 dB** in openEMS across 2.34–2.54 GHz into 25 Ω. Each exceeds the 18 dB design target. The maximum complex S-parameter difference between ngspice and the lossless analytical cascade was **8.01 × 10⁻¹⁶**. The circuit and full-wave responses differ because they represent different physical effects. [Comparison report](results/open_eda/comparison.json) · [Return-loss plot](results/open_eda/return_loss.png) · [Frequency sweep](results/open_eda/return_loss.csv)

The output includes the fixture GDS, an editable ngspice netlist, and a Touchstone file for each solver. For schematic handoff, choose QucsatorRF in Qucs-S, load `openems.s2p` into a 2-port S-parameters file component, and ground its reference pin. The published circuit results were generated by headless ngspice. [Editable deck](results/open_eda/ngspice.cir) · [openEMS Touchstone](results/open_eda/openems.s2p) · [Qucs-S import walkthrough](https://docs.openems.de/en/latest/postproc/qucs.html)

## Nonlinear ACLR and EVM validation

The openEMS results characterize linear passive matching. To verify a PA using this network, connect the verified S-parameter model at consistent reference planes to the active PA in a nonlinear circuit simulator. Use a device model with the memory, bias and thermal behavior relevant to the band and power range. Drive the cascade with the intended modulation, channel bandwidth, power, and peak-to-average ratio.

Measure the in-band and upper and lower adjacent-channel powers with the waveform's prescribed filters and channel offsets. Apply the required ACLR convention and limits. For EVM, demodulate the output against the reference symbols using the specified synchronization, equalization, and normalization procedures. Check both metrics across the planned drive, load, supply, and temperature corners. Repeat on calibrated hardware for sign-off. [Keysight modulated load-pull validation](https://www.keysight.com/us/en/use-cases/validate-modulated-load-pull.html).
