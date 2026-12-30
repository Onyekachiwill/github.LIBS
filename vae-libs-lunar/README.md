# Variational autoencoders for LIBS signal processing

Code for the talk *AI-Driven Spectral Analysis for Lunar Exploration: Variational Autoencoders for LIBS Signal Processing*, IEEE Computer Society Technical Session, Delaware Bay Section, December 11, 2026.

Onyekachi B. Williams, Delaware State University.

## What this does

Laser-induced breakdown spectroscopy (LIBS) spectra carry three problems around 656 nm: the hydrogen (Hα, 656.28 nm) and deuterium (Dα, 656.10 nm) lines are only 0.18 nm apart and blend under Stark broadening, a smooth plasma continuum sits under every line, and shot noise can hide weak lines.

This repository trains a 1-D convolutional variational autoencoder that does **denoising and background correction in one pass**. The encoder compresses a 1,024-pixel spectrum into 16 latent numbers. Two decoders read the same code:

- a **line decoder** (transposed convolutions, softplus output) that rebuilds the emission lines only, with the noise and background removed;
- a **continuum decoder** that outputs 16 Chebyshev coefficients, so the background is smooth by construction and cannot absorb a sharp line.

The method is tested on 20,000 physics-based simulated spectra, where the clean lines and background are known exactly, and compared with Savitzky-Golay smoothing plus asymmetric least-squares baseline removal (SG + ALS).

## Files

| File | Purpose |
|---|---|
| `simulate.py` | Builds train (16,000), validation (2,000) and test (2,000) spectra, 640 to 675 nm, 1,024 pixels. Voigt lines for Ca I, Hα and Dα; random smooth continuum; Poisson and read noise; sub-pixel calibration jitter. Four classes: dry, H2O, D2O, H2O/D2O mixture. |
| `vae.py` | The dual-decoder VAE and its training loop. Optional loss weight on the H/D window (655.3 to 657.1 nm). |
| `evaluate.py` | Runs the three VAEs and SG + ALS on the test set; writes `outputs/metrics.json` and the result figures. |
| `arch_figs.py` | Runs the trained weighted model on one test spectrum and saves its internal outputs (feature maps, latent code, lines, background) for the step-by-step architecture figures. |
| `results_metrics.json` | Metrics from the full 25-epoch run reported in the talk. |

## How to run

Python 3.10 or newer.

```bash
pip install -r requirements.txt

python simulate.py                              # about 1 minute
python vae.py 16 0.005 25 vae_z16               # latent size 16
python vae.py 4  0.005 25 vae_z4                # latent size 4
python vae.py 16 0.005 25 vae_z16_w10 10        # latent size 16, H/D window weighted x10
python evaluate.py
python arch_figs.py
```

`vae.py` arguments: latent size, KL weight β, epochs, model name, and optionally the H/D loss weight (default 1). On a CPU each epoch takes about 30 to 60 seconds. Everything is written to `outputs/`, which is not tracked by git.

## Model

| Part | Layers | Output |
|---|---|---|
| Encoder | 4 × [Conv1D stride 2, BatchNorm, GELU], 32 → 128 channels; flatten; FC to 256 | 256 features |
| Latent | linear heads for μ and log σ²; z = μ + σ · ε | 16 numbers |
| Line decoder | FC to 128 × 64; 4 transposed-conv blocks doubling the length; Conv1D; softplus | 1 × 1024, ≥ 0 |
| Continuum decoder | FC 16 → 64 → 16 Chebyshev coefficients; B(λ) = Σ c_k T_k(λ′) | 1 × 1024, smooth |

Loss = Σ w_i (L̂_i − L_i)² + Σ (B̂_i − B_i)² + β · KL, with β = 0.005 and w_i = 10 inside the H/D window for the weighted model (1 elsewhere). About 4.48 million parameters with a 16-number code. Training: AdamW, one-cycle learning rate peaking at 2e-3, batch size 128, 25 epochs.

## Results on the simulated test set (n = 2,000)

| Metric | SG + ALS | VAE z=4 | VAE z=16 | VAE z=16, weighted |
|---|---|---|---|---|
| Line RMSE, full window | 0.0165 | 0.0131 | 0.0042 | **0.0039** |
| Line RMSE, H/D window | 0.0119 | 0.0295 | 0.0100 | **0.0048** |
| Continuum RMSE | 0.0076 | 0.0076 | **0.0046** | 0.0052 |
| Signal-to-error, H/D window (dB, higher is better) | 18.6 | 10.7 | 20.1 | **26.5** |
| D-fraction MAE, all wet spectra | 0.116 | 0.382 | 0.114 | **0.074** |
| D-fraction MAE, resolved lines (Stark HWHM < 0.12 nm) | **0.040** | 0.398 | 0.093 | 0.069 |
| D-fraction MAE, blended lines (HWHM ≥ 0.20 nm) | 0.209 | 0.380 | 0.126 | **0.076** |

RMSE is in units of each spectrum's 99.5th-percentile intensity. The D fraction, D/(H+D), comes from a two-line Voigt fit on 700 wet test spectra; the same fit on the noise-free truth gives an MAE of 0.002. For reference, the noisy input with the true continuum subtracted gives 18.5 dB in the H/D window.

What this shows:

- Weighting the H/D window in the loss halved the error there and added 6.4 dB, with no change to the architecture.
- SG + ALS is the most accurate when the H and D lines are well separated. The VAE helps where the lines blend, with a D-fraction error about 2.7 times lower.
- A 4-number code is too small; it loses line shape.

Four-class accuracy from the latent code (logistic regression, 5-fold CV, chance 25%): 41.8% (z=4), 78.5% (z=16), 88.5% (z=16 weighted), against 92.7% for PCA(16) on raw spectra. The code was trained to reconstruct spectra, not to classify them.

## Limitations

All results are on simulated spectra. The simulator leaves out self-absorption, time-gated plasma evolution, minor matrix lines and the exact instrument response. The training uses the known clean spectrum, which does not exist for measured data; the next step is to pre-train on simulation and fine-tune on measured lunar simulant (LHS-1D, LMS-1D) and silica gel spectra.

## References

- Kingma, D. P. and Welling, M. Auto-Encoding Variational Bayes. ICLR 2014. arXiv:1312.6114
- Higgins, I. et al. β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. ICLR 2017
- Colaprete, A. et al. Detection of Water in the LCROSS Ejecta Plume. Science 330, 463 (2010). doi:10.1126/science.1186986
- Hydrogen isotope LIBS, isotope shift and broadening. J. Anal. At. Spectrom. (2024). doi:10.1039/D3JA00439B
- NIST Atomic Spectra Database: Hα 656.279 nm, Dα 656.101 nm, Ca I lines (air wavelengths)
