# Micromegas Pulse Reconstruction

**Deconvolution and machine learning for overlapping particle-detector signals.**

This project investigates how to recover individual events from digitized Micromegas-like waveforms. It compares a classical least-squares approach with neural-network models and numerical refinement. Most experiments use **synthetic labelled signals**; ROOT data reading is available as a separate example.

![Overlapping detector pulses](figures/convolved_signal_problem_en.svg)

[![Model smoke test](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/workflows/model-smoke-test.yml/badge.svg)](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/workflows/model-smoke-test.yml) [![Synthetic benchmark](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/workflows/benchmark.yml/badge.svg)](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/workflows/benchmark.yml)

## Approach

- **Fixed detector response:** reconstruct pulse amplitudes using linear least squares.
- **Variable detector response:** explore an encoder–decoder–regressor baseline.
- **Specialist neural network:** combine convolutions, multi-head attention and recurrent layers to predict pulse times, amplitudes and response parameters.
- **Numerical refinement:** improve predicted event parameters with nonlinear optimisation.

![Neural model architecture](figures/transformer_shared_block.png)

## Results

![Measured synthetic benchmark across three noise levels](figures/synthetic_benchmark_en.svg)

*Measured benchmark results from [CI run 46686669529](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/runs/46686669529); [plotted values](docs/benchmark_summary.csv). The English historical figures retain their original numerical traces.*

The main comparison is between a classical inverse problem with a fixed detector response and learned reconstruction when response parameters vary. The learned estimates can be used as initial conditions for nonlinear refinement.

![Timing and amplitude errors](figures/transformer_error_summary_en.svg)

The experiments suggest accurate timing estimates under the tested synthetic conditions; amplitude reconstruction remains more challenging. The figures are **exploratory results, not validated performance on an independent real-detector dataset**.

The original transfer-function parameter comparisons are preserved in the [technical notes](docs/technical_notes.md).

For the full scientific discussion, intermediate models and additional plots, see [Detailed project notes](docs/technical_notes.md).

## Getting started

The saved Keras checkpoint was successfully loaded and used for a one-waveform synthetic reconstruction test on **Python 3.11 with TensorFlow CPU 2.16.2**. These are useful starting versions for reproducing the check.

From the repository root, in a Python 3.11 virtual environment:

```bash
python -m pip install "tensorflow==2.16.2" "numpy<2" -r requirements.txt
```

### Verify the saved model

```bash
python -m scripts.check_model
```

This short check loads `models/best_model.keras`, performs one prediction and one bounded refinement step, and verifies finite reconstructed samples. It is also run automatically by [GitHub Actions](.github/workflows/model-smoke-test.yml). **Passing this smoke test does not establish reconstruction accuracy or validate results on real detector data.**

### Quantitative synthetic benchmark

```bash
python -m scripts.benchmark --samples 32 --seed 2026 --noise 0.03 --output benchmark
```

This compares a nominal-response nonnegative least-squares baseline, the saved network, and the same network with one bounded time/amplitude refinement pass on identical waveforms. The generator provides the true synthetic center and total amplitude to both methods; the baseline uses those to define its candidate bins and normalize amplitudes. The benchmark reports exact-bin precision/recall, amplitude errors for matched pulses, relative waveform error and timings. Results are saved as CSV and JSON with checkpoint SHA-256 and environment metadata. Timing is hardware dependent; the fixed evaluation seed does not guarantee bitwise inference across platforms.

The benchmark is synthetic and uses the existing generator; it is not independent detector validation, nor a comprehensive comparison against all classical reconstruction techniques. The automated workflow evaluates 64 paired synthetic waveforms at each of three noise levels (0%, 3% and 10% of clean waveform peak). The summary also includes a paired percentile bootstrap interval for the mean waveform-error difference relative to NNLS, resampling whole waveforms. The interval describes synthetic-sample variability, not detector-level uncertainty.

### Example benchmark results

[Recorded CI run: 64 waveforms, seed 2026](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/runs/46686669529). Mean relative L2 error against the clean synthetic waveform:

| Noise standard deviation / peak | Nominal NNLS | Network | Network + refinement |
| --- | ---: | ---: | ---: |
| 0% | 17.05% | 19.79% | 5.71% |
| 3% | 17.13% | 20.11% | 6.33% |
| 10% | 17.50% | 20.16% | 7.24% |

At 3% noise, the paired mean error difference between the refined network and nominal NNLS is −10.80 percentage points (95% percentile bootstrap interval: −14.30 to −7.81 points). The unrefined network has a larger mean waveform error than NNLS at all three noise levels. The refined model improves waveform agreement, but waveform agreement does not imply perfect recovery of individual pulses.

These results apply only to the existing synthetic generator, checkpoint and oracle center/total-amplitude inputs. The same seed is used across noise levels; this is not 192 independent waveforms. The benchmark artifacts contain full detection metrics and timing results.

### Run the full synthetic demonstration

To run inference and numerical refinement using the bundled Keras checkpoint:

```bash
python src/sampler.py
```

To train a new model:

```bash
python src/transformer_model.py
```

Training generates a large synthetic dataset and can require significant memory and computation. To try resuming from `models/best_model.keras`, run:

```bash
python src/transformer_model.py --resume
```

The dependency list itself is **not a version-pinned lockfile**. The installation command above selects the TensorFlow version verified by the automated smoke test. Other TensorFlow/Keras versions may require changes.

## Main files

| Path | Description |
| --- | --- |
| [`src/deconvolution.py`](src/deconvolution.py) | Classical reconstruction routines |
| [`src/signal_generator.py`](src/signal_generator.py) | Synthetic data generation |
| [`src/transformer_model.py`](src/transformer_model.py) | Neural architecture and training |
| [`src/sampler.py`](src/sampler.py) | Inference and numerical refinement |
| [`src/result_reader.py`](src/result_reader.py) | Visualise saved reconstruction results |
| [`src/root_reader.py`](src/root_reader.py) | Example ROOT waveform reader |
| [`models/`](models/) | Pretrained Keras models |
| [`figures/`](figures/) | Model diagrams and experimental results |

The ROOT example currently uses a **hard-coded local filename and event index**. Edit these in `src/root_reader.py` before using your own data; ROOT files are not included.

## Scope

This is a research and exploration project rather than a production reconstruction system. An automated smoke test and a small synthetic benchmark are included, but a comprehensive test suite is not yet available. The numerical results mainly concern synthetically generated waveforms, and model training does not yet guarantee identical results across runs.

## Reproducibility roadmap

- Extend the benchmark to additional pulse-separation and transfer-function regimes.
- Compare against stronger classical inverse-problem baselines and independent datasets.
- Configurable ROOT input and validation with independent real-detector data where access permits.

These are future evaluation steps beyond the current synthetic benchmark.

## Further reading

[Detailed methodology, figures, experiments and future directions](docs/technical_notes.md).
