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

The synthetic experiments quantify timing and amplitude reconstruction, complementing the waveform-level benchmark.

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

This short check loads `models/best_model.keras`, performs one prediction and one bounded refinement step, and verifies finite reconstructed samples. It is also run automatically by [GitHub Actions](.github/workflows/model-smoke-test.yml). The quantitative benchmark below evaluates reconstruction accuracy on synthetic signals.

### Quantitative synthetic benchmark

```bash
python -m scripts.benchmark --samples 32 --seed 2026 --noise 0.03 --output benchmark
```

This compares a nominal-response nonnegative least-squares baseline, the saved network, and the same network with one bounded time/amplitude refinement pass on identical waveforms. The generator provides the true synthetic center and total amplitude to both methods; the baseline uses those to define its candidate bins and normalize amplitudes. The benchmark reports exact-bin precision/recall, amplitude errors for matched pulses, relative waveform error and timings. Results are saved as CSV and JSON with checkpoint SHA-256 and environment metadata. The fixed seed specifies the evaluation dataset; timings depend on the execution environment.

The benchmark evaluates the three reconstruction methods on controlled synthetic signals. The automated workflow evaluates 64 paired synthetic waveforms at each of three noise levels (0%, 3% and 10% of clean waveform peak). The summary also includes a paired percentile bootstrap interval for the mean waveform-error difference relative to NNLS, resampling whole waveforms. The interval describes synthetic-sample variability, not detector-level uncertainty.

### Waveform-only conditioning

The original benchmark supplies both methods with the true synthetic center and total amplitude. For a more realistic synthetic stress test, estimate these inputs from the noisy waveform using a single nominal-response matched filter and nonnegative least-squares scale:

```bash
python -m scripts.benchmark --samples 64 --seed 2026 --noise 0.03 --conditioning estimated --output benchmark_estimated
```

This mode does not use labelled pulse locations or amplitudes during inference. It shares the same estimated inputs between NNLS and the network, reports conditioning error and preprocessing time, and retains the original oracle experiment as a controlled comparison. The network was trained with oracle conditioning, so this is a distribution-shift stress test, not a claim of detector performance. Both modes are run by the benchmark workflow. The table below describes the **original oracle** run only.

### Measured waveform-only stress test

[CI run 46707965158](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/runs/46707965158), 64 waveforms per noise level, seed 2026. Entries are mean relative L2 clean-waveform error / exact-bin recall:

| Noise | Nominal NNLS | Network | Network + refinement |
| --- | ---: | ---: | ---: |
| 0% | 2.33% / 36.28% | 6.50% / 68.73% | 2.76% / 65.49% |
| 3% | 2.66% / 32.74% | 7.12% / 60.47% | 3.34% / 56.05% |
| 10% | 4.37% / 26.84% | 7.13% / 64.01% | 4.45% / 55.46% |

At 3% noise, the paired mean waveform-error difference (refined network minus nominal NNLS) is +0.68 percentage points (95% bootstrap interval +0.47 to +0.91 points). At 10% noise the interval includes zero (−0.31 to +0.48 points). NNLS has lower mean waveform error in this experiment; the learned methods have substantially higher exact-bin recall and lower matched-amplitude MAE. Accurate waveform reconstruction and recovery of individual pulses are distinct objectives. Estimated nominal amplitudes can also absorb response mismatch, so the oracle and estimated modes are different conditioning regimes, not nested measures of performance. The run artifacts contain the full metrics.

### Example benchmark results

[Recorded CI run: 64 waveforms, seed 2026](https://github.com/Lukazzz-RZ/ML-particle-pulse-reconstruction/actions/runs/46686669529). Mean relative L2 error against the clean synthetic waveform:

| Noise standard deviation / peak | Nominal NNLS | Network | Network + refinement |
| --- | ---: | ---: | ---: |
| 0% | 17.05% | 19.79% | 5.71% |
| 3% | 17.13% | 20.11% | 6.33% |
| 10% | 17.50% | 20.16% | 7.24% |

At 3% noise, the paired mean error difference between the refined network and nominal NNLS is −10.80 percentage points (95% percentile bootstrap interval: −14.30 to −7.81 points). The hybrid method combines learned initial estimates with numerical refinement to achieve the lowest mean waveform error in this benchmark. Separate pulse-level metrics quantify recovery of individual events.

These results apply only to the existing synthetic generator, checkpoint and oracle center/total-amplitude inputs. The same 64 underlying waveforms are evaluated across the three noise levels. The benchmark artifacts contain full detection metrics and timing results.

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

The installation command selects the TensorFlow version verified by the automated checks.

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

## Read detector waveforms

```bash
python -m src.root_reader path/to/events.root --event 350 --output waveform.png
```

The reader accepts ROOT event trees containing `timestamp`, `signal_ids` and `signal_values`, with configurable tree name and samples per channel. The [ROOT reader tests](.github/workflows/root-reader.yml) verify sample decoding and a generated ROOT fixture. The reconstruction benchmark uses the synthetic data generator; the reader provides a separate interface for compatible experimental files.

## Citation

See [CITATION.cff](CITATION.cff) for software citation metadata.

## Further reading

[Detailed methodology, figures and experiments](docs/technical_notes.md).
