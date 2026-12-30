"""Physics-informed simulation of LIBS spectra around the H-alpha / D-alpha region.

Window: 640-675 nm, 1024 pixels (~0.034 nm/px).
Lines (air wavelengths, NIST ASD):
  H-alpha 656.279 nm, D-alpha 656.101 nm (isotope shift 0.178 nm)
  Ca I 643.907, 646.257, 649.378, 671.769 nm (matrix lines)
Classes: 0 dry, 1 H2O-saturated, 2 D2O-saturated, 3 H2O/D2O mixture.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "outputs"); os.makedirs(OUTDIR, exist_ok=True)
import numpy as np
from scipy.special import voigt_profile

WL = np.linspace(640.0, 675.0, 1024)
H_ALPHA, D_ALPHA = 656.279, 656.101
CA_LINES = np.array([643.907, 646.257, 649.378, 671.769])
CA_REL = np.array([1.0, 0.75, 0.85, 0.55])
CLASS_NAMES = ["Dry", "H$_2$O", "D$_2$O", "H$_2$O/D$_2$O mix"]
INSTR_SIGMA = 0.035  # nm, instrument Gaussian


def line(center, amp, gamma, sigma=INSTR_SIGMA):
    p = voigt_profile(WL - center, sigma, gamma)
    return amp * p / voigt_profile(0.0, sigma, gamma)  # peak-normalised


def simulate(n, seed=0, snr_range=(15, 200)):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, WL.size), np.float32)      # measured (noisy, with continuum)
    L = np.zeros_like(X)                          # clean line spectrum
    B = np.zeros_like(X)                          # continuum
    LH = np.zeros_like(X)                         # H/D lines only
    meta = {k: np.zeros(n, np.float32) for k in ["cls", "dfrac", "amp_hd", "gamma_hd", "snr"]}
    x = (WL - WL.mean()) / (np.ptp(WL) / 2)
    for i in range(n):
        c = rng.integers(4)
        if c == 0:
            amp_hd, dfrac = rng.uniform(0.0, 0.04), rng.uniform(0, 0.02)
        elif c == 1:
            amp_hd, dfrac = rng.uniform(0.05, 0.9), rng.uniform(0.0, 0.02)
        elif c == 2:
            amp_hd, dfrac = rng.uniform(0.05, 0.9), rng.uniform(0.9, 0.99)
        else:
            amp_hd, dfrac = rng.uniform(0.05, 0.9), rng.uniform(0.15, 0.85)
        g_hd = rng.uniform(0.04, 0.30)            # Stark Lorentzian HWHM (nm)
        hd = line(H_ALPHA, amp_hd * (1 - dfrac), g_hd) + line(D_ALPHA, amp_hd * dfrac, g_hd)
        ca_amp = rng.uniform(0.6, 1.4)
        g_ca = rng.uniform(0.01, 0.05)
        ca = sum(line(c0, ca_amp * r * rng.uniform(0.9, 1.1), g_ca) for c0, r in zip(CA_LINES, CA_REL))
        lines = hd + ca
        # continuum: smooth bremsstrahlung/recombination-like background
        coef = rng.normal(0, 1, 4) * np.array([1, 0.3, 0.15, 0.05])
        base = rng.uniform(0.3, 2.5) * (1 + 0.25 * np.polynomial.chebyshev.chebval(x, coef))
        base = np.clip(base, 0.05, None)
        shift = rng.normal(0, 0.5)                # sub-pixel calibration jitter (applied to truth too)
        sh = lambda y: np.interp(np.arange(WL.size) - shift, np.arange(WL.size), y)
        lines, base, hd = sh(lines), sh(base), sh(hd)
        clean = lines + base
        snr = rng.uniform(*snr_range)             # SNR of the strongest Ca line
        scale = snr ** 2 / ca_amp                 # counts per unit so that Poisson SNR ~ snr
        noisy = rng.poisson(clean * scale) / scale + rng.normal(0, 0.01, WL.size)
        X[i], L[i], B[i], LH[i] = noisy, lines, base, hd
        meta["cls"][i], meta["dfrac"][i], meta["amp_hd"][i] = c, dfrac, amp_hd
        meta["gamma_hd"][i], meta["snr"][i] = g_hd, snr
    return X, L, B, LH, meta


if __name__ == "__main__":
    for name, n, seed in [("train", 16000, 1), ("val", 2000, 2), ("test", 2000, 3)]:
        X, L, B, LH, meta = simulate(n, seed)
        np.savez_compressed(f"{OUTDIR}/{name}.npz", X=X, L=L, B=B, LH=LH, **meta)
        print(name, X.shape)
