import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "outputs"); os.makedirs(OUTDIR, exist_ok=True)
import json, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import curve_fit
from scipy.special import voigt_profile
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from simulate import WL, H_ALPHA, D_ALPHA, INSTR_SIGMA
from vae import VAE, load

OUT = os.path.join(OUTDIR, "fig") + "/"
os.makedirs(OUT, exist_ok=True)
BG, INK, MUTED = "#FFFFFF", "#1F2430", "#5F6670"
C_TRUE, C_VAE, C_CLS, C_Z4 = INK, "#2a78d6", "#eb6834", "#1baf7a"
CLS_COL = ["#6B6F78", "#2a78d6", "#eb6834", "#1baf7a"]
CLS_NAME = ["Dry", "H₂O", "D₂O", "H₂O/D₂O mix"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.facecolor": BG, "figure.facecolor": BG,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E3E7EC",
                     "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2})

te = load("test")
n = len(te["X"])

# ---------- VAE inference ----------
def run(tag, zdim):
    m = VAE(zdim); m.load_state_dict(torch.load(f"{OUTDIR}/{tag}.pt")); m.eval()
    with torch.no_grad():
        l, b, mu, _ = m(torch.tensor(te["Xn"], dtype=torch.float32), sample=False)
    return l.numpy(), b.numpy(), mu.numpy()
L16, B16, Z16 = run("vae_z16", 16)
L4, B4, Z4 = run("vae_z4", 4)
LW, BW, ZW = run("vae_z16_w10", 16)
C_W = "#eda100"

# ---------- classical: Savitzky-Golay + asymmetric least squares ----------
def als(y, lam=1e5, p=0.01, it=10):
    m = len(y); D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(m, m - 2))
    DD = lam * D.dot(D.T); w = np.ones(m)
    for _ in range(it):
        W = sparse.spdiags(w, 0, m, m); zb = spsolve((W + DD).tocsc(), w * y)
        w = p * (y > zb) + (1 - p) * (y < zb)
    return zb
Xs = savgol_filter(te["Xn"], 11, 3, axis=1)
Bc = np.array([als(y) for y in Xs]); Lc = np.clip(Xs - Bc, 0, None)

Ln, Bn = te["Ln"], te["Bn"]
hd = (WL > 655.3) & (WL < 657.1)
rmse = lambda a, b, msk=slice(None): float(np.sqrt(np.mean((a[:, msk] - b[:, msk]) ** 2)))
metrics = {}
for name, l, b in [("VAE z=16", L16, B16), ("VAE z=16 weighted", LW, BW), ("VAE z=4", L4, B4), ("SG + ALS", Lc, Bc), ("Raw input", te["Xn"] - Bn, Bn * 0)]:
    metrics[name] = {"line_rmse": rmse(l, Ln), "hd_rmse": rmse(l, Ln, hd), "cont_rmse": rmse(b, Bn)}
    # SNR gain in the H/D window (signal power / residual power)
    sig = np.mean(Ln[:, hd] ** 2)
    metrics[name]["hd_snr_db"] = float(10 * np.log10(sig / np.mean((l[:, hd] - Ln[:, hd]) ** 2)))

# ---------- D fraction from a two-line Voigt fit ----------
wl_hd = WL[hd]
def two_line(w, aH, aD, g, sh):
    norm = voigt_profile(0.0, INSTR_SIGMA, g)
    return (aH * voigt_profile(w - H_ALPHA - sh, INSTR_SIGMA, g) + aD * voigt_profile(w - D_ALPHA - sh, INSTR_SIGMA, g)) / norm
def dfrac_fit(y):
    try:
        p, _ = curve_fit(two_line, wl_hd, y, p0=[y.max() / 2, y.max() / 2, 0.1, 0.0],
                         bounds=([0, 0, 0.005, -0.06], [10, 10, 0.6, 0.06]), maxfev=4000)
        return p[1] / (p[0] + p[1] + 1e-9), p[0] + p[1]
    except Exception:
        return np.nan, np.nan
wet = np.where(te["cls"] > 0)[0][:700]
dtrue = te["dfrac"][wet]
dres = {}
for name, l in [("Ground-truth lines", Ln), ("VAE z=16", L16), ("VAE z=16 weighted", LW), ("VAE z=4", L4), ("SG + ALS", Lc)]:
    est = np.array([dfrac_fit(l[i, hd])[0] for i in wet])
    dres[name] = est
    metrics.setdefault(name, {})["dfrac_mae"] = float(np.nanmean(np.abs(est - dtrue)))
    metrics[name]["dfrac_mae_resolved"] = float(np.nanmean(np.abs(est - dtrue)[te["gamma_hd"][wet] < 0.12]))
    metrics[name]["dfrac_mae_blended"] = float(np.nanmean(np.abs(est - dtrue)[te["gamma_hd"][wet] >= 0.2]))

# ---------- latent representation -> 4-class classification ----------
y = te["cls"].astype(int)
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
acc = {"VAE latent z=16": cross_val_score(clf(), Z16, y, cv=5).mean(),
       "VAE latent z=4": cross_val_score(clf(), Z4, y, cv=5).mean(),
       "VAE latent z=16 weighted": cross_val_score(clf(), ZW, y, cv=5).mean(),
       "PCA(16) of raw spectra": cross_val_score(make_pipeline(StandardScaler(), PCA(16), LogisticRegression(max_iter=3000)), te["Xn"], y, cv=5).mean()}
metrics["classification_acc_5fold"] = {k: float(v) for k, v in acc.items()}
metrics["n_test"] = int(n); metrics["n_dfrac_eval"] = int(len(wet))
json.dump(metrics, open(os.path.join(OUTDIR, "metrics.json"), "w"), indent=1)
print(json.dumps(metrics, indent=1))

# ================= FIGURES =================
def save(fig, name):
    fig.savefig(OUT + name, dpi=200, bbox_inches="tight"); plt.close(fig)

# Fig 1: simulated dataset, clean H/D region per class
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
i0 = np.where((te["cls"] == 3) & (te["snr"] > 40) & (te["snr"] < 60))[0][0]
ax[0].plot(WL, te["Xn"][i0], color=MUTED, lw=1, label="Simulated measurement")
ax[0].plot(WL, Ln[i0] + Bn[i0], color=INK, lw=1.6, label="Clean spectrum")
ax[0].plot(WL, Bn[i0], color=C_CLS, lw=2, ls="--", label="Continuum")
pk = te["Xn"][i0]
for w, t in [(643.907, "Ca I"), (646.257, "Ca I"), (649.378, "Ca I"), (656.28, "Hα/Dα"), (671.769, "Ca I")]:
    k = np.argmin(abs(WL - w)); ax[0].text(w, pk[max(0,k-3):k+4].max() + 0.02, t, ha="center", fontsize=12, color=INK)
ax[0].set_ylim(top=pk.max() + 0.12)
ax[0].set(xlabel="Wavelength (nm)", ylabel="Normalised intensity"); ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=12)
for c in [1, 2, 3]:
    j = np.where((te["cls"] == c) & (te["gamma_hd"] < 0.08) & (te["amp_hd"] > 0.5))[0][0]
    y_ = te["LH"][j] / te["LH"][j].max()
    ax[1].plot(WL, y_, color=CLS_COL[c], label=f"{CLS_NAME[c]} (D frac {te['dfrac'][j]:.2f})")
ax[1].axvline(H_ALPHA, color=MUTED, lw=1, ls=":"); ax[1].axvline(D_ALPHA, color=MUTED, lw=1, ls=":")
ax[1].text(H_ALPHA + 0.02, 1.07, "Hα 656.28", fontsize=11, color=MUTED); ax[1].text(D_ALPHA - 0.02, 1.07, "Dα 656.10", fontsize=11, color=MUTED, ha="right")
ax[1].set(xlim=(655.4, 657.0), ylim=(0, 1.15), xlabel="Wavelength (nm)", ylabel="Normalised H/D emission"); ax[1].legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
save(fig, "fig1_dataset.png")

# Fig 2: denoising + background example
i = np.where((te["cls"] == 3) & (te["snr"] > 25) & (te["snr"] < 35) & (te["gamma_hd"] < 0.1) & (te["amp_hd"] > 0.3))[0][0]
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
ax[0].plot(WL, te["Xn"][i], color=MUTED, lw=1, label="Noisy input")
ax[0].plot(WL, Bn[i], color=INK, lw=2, label="True continuum")
ax[0].plot(WL, B16[i], color=C_VAE, lw=2.5, ls="--", label="VAE continuum")
ax[0].plot(WL, Bc[i], color=C_CLS, lw=2, ls=":", label="ALS continuum")
ax[0].set(xlabel="Wavelength (nm)", ylabel="Normalised intensity"); ax[0].legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
m_ = (WL > 655.4) & (WL < 657.0)
ax[1].plot(WL[m_], te["Xn"][i, m_] - Bn[i, m_], color=MUTED, lw=1, label="Noisy (continuum removed)")
ax[1].plot(WL[m_], Ln[i, m_], color=INK, lw=2.2, label="Ground truth")
ax[1].plot(WL[m_], L16[i, m_], color=C_VAE, lw=2.5, ls="--", label="VAE z=16")
ax[1].plot(WL[m_], Lc[i, m_], color=C_CLS, lw=2, ls=":", label="SG + ALS")
ax[1].plot(WL[m_], LW[i, m_], color=C_W, lw=2.5, ls="-.", label="VAE z=16 weighted")
ax[1].axvline(H_ALPHA, color=MUTED, lw=1, ls=":"); ax[1].axvline(D_ALPHA, color=MUTED, lw=1, ls=":")
ax[1].set(xlabel="Wavelength (nm)", ylabel="Line intensity"); ax[1].legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.suptitle(f"Test spectrum: H₂O/D₂O mixture, true D fraction {te['dfrac'][i]:.2f}, Ca-line SNR ≈ {te['snr'][i]:.0f}", fontsize=14, color=INK)
save(fig, "fig2_example.png")

# Fig 3: weak-feature preservation vs H/D line SNR
noise_sd = np.std(te["Xn"][:, (WL > 660) & (WL < 662)] - Bn[:, (WL > 660) & (WL < 662)] - Ln[:, (WL > 660) & (WL < 662)], axis=1)
hd_snr = Ln[:, hd].max(1) / noise_sd
area = lambda l: l[:, hd].sum(1)
bins = np.array([1, 3, 5, 10, 20, 50, 200])
fig, ax = plt.subplots(figsize=(10, 5.2))
for name, l, col, ls in [("VAE z=16", L16, C_VAE, "-"), ("VAE z=16 weighted", LW, C_W, "-."), ("VAE z=4", L4, C_Z4, "--"), ("SG + ALS", Lc, C_CLS, ":")]:
    err = np.abs(area(l) - area(Ln)) / np.maximum(area(Ln), 1e-6)
    med = [np.median(err[(hd_snr >= a) & (hd_snr < b) & (te["cls"] > 0)]) * 100 for a, b in zip(bins[:-1], bins[1:])]
    ax.plot(np.sqrt(bins[:-1] * bins[1:]), med, marker="o", ms=9, color=col, ls=ls, label=name)
ax.set(xscale="log", yscale="log", xlabel="H/D line peak SNR (single shot)", ylabel="Median |area error| (%)")
ax.set_xticks([2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100"])
ax.legend(); save(fig, "fig3_weak.png")

# Fig 4: latent space (LDA projection, supervised, for visualisation only)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
for a, Z, ttl in [(ax[0], Z16, "Latent z (16-D), VAE z=16"), (ax[1], te["Xn"], "Raw spectra (1024-D)")]:
    pz = LDA(n_components=2).fit_transform(StandardScaler().fit_transform(Z) if Z.shape[1] < 100 else PCA(16).fit_transform(Z), y)
    for c in range(4):
        sm = y == c
        a.scatter(pz[sm, 0], pz[sm, 1], s=10, alpha=0.6, color=CLS_COL[c], label=CLS_NAME[c], edgecolors="none")
    a.set(xlabel="Discriminant 1", ylabel="Discriminant 2", title=ttl)
ax[0].legend(markerscale=2.5, fontsize=12)
save(fig, "fig4_latent.png")

# Fig 5: D-fraction recovery parity
fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
for a, name, col in [(ax[0], "SG + ALS", C_CLS), (ax[1], "VAE z=16", C_VAE), (ax[2], "VAE z=16 weighted", C_W)]:
    a.scatter(dtrue, dres[name], s=10, alpha=0.5, color=col, edgecolors="none")
    a.plot([0, 1], [0, 1], color=INK, lw=1.2)
    a.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="True D fraction"); a.set_title(f"{name}: MAE {metrics[name]['dfrac_mae']:.3f}", fontsize=15)
ax[0].set_ylabel("Estimated D fraction (two-line Voigt fit)")
save(fig, "fig5_dfrac.png")

# Fig 6: training curve
fig, ax = plt.subplots(figsize=(8, 4.6))
for tag, col, lab in [("vae_z16", C_VAE, "z=16"), ("vae_z16_w10", C_W, "z=16 weighted"), ("vae_z4", C_Z4, "z=4")]:
    h = json.load(open(f"{OUTDIR}/{tag}_hist.json"))
    ax.plot([e["epoch"] for e in h], [e["val_mse"] for e in h], color=col, marker="o", ms=5, label=lab)
ax.set(yscale="log", xlabel="Epoch", ylabel="Validation MSE"); ax.legend()
save(fig, "fig6_training.png")
print("figures done")
