# Nonlinear audio processing with oversampling and adaptive techniques

Companion code for the manuscript *"Enhanced Nonlinear Signal Processing with Oversampling and Adaptive Techniques for Audio Distortion and Harmonic Enhancement"* (*Multimedia Tools and Applications*).

This repository provides standalone simulation scripts alongside the reproducibility package for the revised manuscript (covering aliasing-to-signal ratio, harmonic distortion, filter characteristics, integrator errors, and CPU load).

## Quick start

```bash
pip install -r requirements.txt      # numpy, scipy, numba, matplotlib
python run_all.py                    # full pipeline, one log per script in ./results/
python run_all.py --quick            # same, with a short CPU benchmark (20 repetitions)
```

The first run is slower because numba compiles the sample-by-sample models (hysteresis, biquad, subharmonic generator); later runs reuse the cache. Every standalone simulation script can also be run on its own from the same folder.

## Repository map

| File | Role | Output |
| --- | --- | --- |
| `ueval.py` | Evaluation protocol and oversampling chain (library) | – |
| `archs.py` | All processors of the paper (library) | – |
| `filter_characteristics.py` | Anti-aliasing filter properties | printed table |
| `e1_saturators.py` | Saturator comparison | `e1_saturators.csv` |
| `e3_design.py` | Filter and oversampling-factor sweep | `e3_design.csv` |
| `run_ablation.py` | Ablation of every enhancement | `ablation.csv` |
| `hyst_study.py` | Hysteresis integrator error (original derivative estimate) | printed table |
| `hyst_study2.py` | Hysteresis integrator error (two derivative estimates) | printed table |
| `benchmark_all.py` | CPU load and algorithmic latency | `benchmark_all.csv` |
| `make_figures.py` | Generates summary plots and baseline/enhanced metric comparisons | metric data & plots |
| `run_all.py` | Runs everything and stores logs | `results/*.log` |

## Standalone processor scripts

The repository also includes self-contained simulation scripts covering the individual processor families:

- **Rectifiers (`recti_prim.py`, `recti2_prim.py`):** Half-wave rectification with threshold θ and exponential diode rectification under baseline and oversampled paths.
- **Saturators (`sat2_prim.py`):** Static nonlinear saturation characteristics under baseline and 4× oversampled paths.
- **Dropout nonlinearities (`drop_time.py`, `13.py`, `spec_drop.py`):** Static threshold dropout, envelope-modulated dynamic dropout, and frequency-dependent dropout with and without 4× oversampling.
- **Double soft clipper (`con.py`, `dob.py`):** Static and envelope-adaptive continuous cubic soft-clipping architectures with and without 4× oversampling.
- **Harmonic and subharmonic generators (`har.py`, `v1_2.py`):** Static and adaptive harmonic/subharmonic excitation as well as direction-change and hysteresis-based subharmonic frequency division.
- **Jiles–Atherton hysteresis (`h.py`):** Magnetic hysteresis integration comparing baseline and oversampled Runge–Kutta formulations.
- **Nonlinear biquad (`v1.py`, `v1_prim.py`):** Transposed Direct Form II second-order filtering with state nonlinearities (`tanh`, `sin`, soft-clipping), state bounding, and 4× oversampling.

## Evaluation protocol (`ueval.py`)

One protocol is used for every processor, so that all aliasing numbers are commensurate.

- **Test signal.** A steady-state sine of 2 s: the first 0.5 s (start-up transient) is discarded, the next 1 s is analysed, and the last 0.5 s is a guard interval so that resampler edge effects never enter the analysis window. Test frequencies (97, 229, 997, 1403, 2503 and 4229 Hz) are chosen so that fs · R / f0 is never an integer for any oversampling factor R used; otherwise aliased partials would coincide with harmonics.
- **ASR (`asr_db`).** ASR = 10 · log10(∑_A |X[k]|² / ∑_H |X[k]|²) in dB, with H the bins within ±8 Hz of m · f0 (up to 20 kHz) and A all other bins in 20 Hz–20 kHz. A Kaiser window (β = 18) gives leakage below −150 dB; values below −150 dB are clamped to the measurement floor. Lower ASR means less aliasing.
- **THD (`thd_pct`).** 100 · sqrt(∑_{m ≥ 2} P_m / P_1) on the same harmonic grid (noise is not included, so this is THD, not THD+N).
- **Filters.** All anti-aliasing filters are causal. `make_aa` builds the Butterworth or elliptic IIR stages, `fir_kaiser` the linear-phase 80 dB FIR (pass edge 20 kHz, stop edge 24.1 kHz), and `filter_report` the passband loss, stopband attenuation, group delay and operation count.
- **Oversampling chain (`run`).** `run(nl, x, R, aa, fir)` upsamples by R, applies the nonlinearity `nl` at the high rate, filters and decimates. The standard configuration (`BW12` in `archs.py`) is the causal IIR chain: zero-stuffing, 12th-order Butterworth anti-imaging, nonlinearity, 12th-order Butterworth anti-aliasing (cut-off 0.9 · fs/2 = 19.845 kHz), decimation.

## The processors (`archs.py`)

| Group | Functions | Notes |
| --- | --- | --- |
| Control signals | `env_lp`, `hp_env` | Envelope E = LP_50Hz(|x|) and spectral feature F = LP_50Hz(|HP_1kHz(x)|), both causal. |
| Rectifiers | `fwr`, `hwr(θ)`, `diode(α, β)` | Full-wave, half-wave and diode rectifier. |
| Dropout | `drop_static`, `drop_dynamic`, `drop_freq` | Abrupt mute, envelope-modulated and frequency-dependent threshold, B(t) = B0 · (1 + k · E + m · F). |
| Double soft clipper | `dsc_as_implemented`, `dsc_continuous` | Discontinuous (earlier code) and continuous (Chowdhury, 2020) variants, each with static and envelope-adaptive gain g(t) = g0 · (1 + kg · E). |
| Harmonic exciter | `exciter_core`, `exciter` | Static (kf = 0) and adaptive exciter, y = 0.5 · x + 0.5 · (ke · E + kf · F) · tanh(xh / Vt). |
| Hysteresis | `hyst_solve`, `hyst_nl` | Jiles–Atherton model; explicit Euler, RK2, RK4 and implicit trapezoidal rule (numba). |
| Nonlinear biquad | `biquad`, `biquad_nl` | Transposed direct form II with `sin` or `tanh` in the state update and state limit S = 50 (numba). |
| Subharmonic generator | `subharmonic`, `sq_half_*`, `env_follow` | Variants `base`, `hyst` (hysteresis detector only) and `full` (4× oversampling, Chebyshev filters). |

## Scripts

- `filter_characteristics.py` prints passband loss, stopband attenuation, group delay and cost per sample for Butterworth-8/10/12, an elliptic design and the 80 dB Kaiser FIR at 176.4 kHz.
- `e1_saturators.py` compares hard clipper, `tanh`, rational soft clippers and Chowdhury's cubic soft clipper at several frequencies and input levels. It reports ASR without oversampling, with 4× oversampling (causal Butterworth and linear-phase FIR), plus THD and output peak.
- `e3_design.py` sweeps the oversampling factor (2×, 4×, 8×) and the anti-aliasing design (Butterworth 8/10/12, elliptic, polyphase + Butterworth, Kaiser FIR) on three stress cases.
- `run_ablation.py` toggles each enhancement individually: oversampling, static versus adaptive variants, diode parameters, integrator type, biquad nonlinearity and subharmonic variants. It reports ASR and THD (SFR in dB for the subharmonic generator). Note: THD of the full-wave rectifier is not meaningful (no energy at f0).
- `hyst_study.py` computes the steady-state RMS error of Euler, RK2, RK4 and trapezoidal integrators against an RK4 reference (64× the base rate) over several input peaks, frequencies and solver rates, and reports implicit-solver non-convergence. `hyst_study2.py` repeats the comparison with two input-derivative estimators.
- `benchmark_all.py [repetitions]` measures CPU load for 15 processor variants at the base rate and with 4× oversampling (512-sample buffers at 44.1 kHz, 50 warm-up iterations, default 300 timed iterations, fixed noise seed). It also prints algorithmic latency.
- `make_figures.py` produces summary plots and recomputes the baseline/enhanced metric pairs (ASR, ΔASR, THD or SFR, spectral-centroid shift).

## What to expect

Deterministic results (ASR, THD, SFR, solver errors, filter characteristics) use no random numbers and reproduce on any machine to the printed precision; last-digit differences are possible between library versions. Compare with `expected_results/`. The results were reproduced on Windows 11 and Linux.

CPU and latency results depend on the machine and must be regenerated on the reader's hardware; compare the ordering and order of magnitude of the loads.

## Scope and limitations

- This is a Python/NumPy/SciPy/numba reference implementation; CPU figures refer to it and not to compiled plug-in builds.
- The nonlinear biquad (fc = 1 kHz, Q = 8) produces no aliasing above the measurement floor (about −148 dB) in the test; no suppression is claimed for it.
- For the subharmonic generator the harmonic grid is m · f0 / 2 and the sub-to-fundamental ratio (SFR) is reported instead of ASR.

## Environment, license, citation

**Environment:** Python 3.10 (64-bit), NumPy 1.26.0, SciPy 1.11.4, numba 0.59.0, matplotlib 3.8.0.

**License:** MIT (see `LICENSE` file for details).

Please cite the manuscript: *"Enhanced Nonlinear Signal Processing with Oversampling and Adaptive Techniques for Audio Distortion and Harmonic Enhancement"* (*Multimedia Tools and Applications*).
*(Note: The archived release/Zenodo DOI will be updated upon publication.)*
