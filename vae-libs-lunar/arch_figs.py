"""Pictures for the step-by-step VAE architecture slides, from the trained H/D-weighted model."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "outputs"); os.makedirs(OUTDIR, exist_ok=True)
import numpy as np, torch, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vae import VAE, load, CHEB
from simulate import WL

OUT = os.path.join(OUTDIR, "arch") + "/"; os.makedirs(OUT, exist_ok=True)
INK, MUTED, BLUE, ORANGE, GOLD = "#0E1A2B", "#5F6670", "#2A78D6", "#EB6834", "#EDA100"
te = load("test")
i = int(np.where((te["cls"] == 3) & (te["snr"] > 25) & (te["snr"] < 35) & (te["gamma_hd"] < 0.1) & (te["amp_hd"] > 0.3))[0][0])
x = torch.tensor(te["Xn"][i:i + 1], dtype=torch.float32)
m = VAE(16); m.load_state_dict(torch.load(os.path.join(OUTDIR, "vae_z16_w10.pt"))); m.eval()

acts = {}
def hook(name):
    def f(_, __, out): acts[name] = out.detach()[0].numpy()
    return f
for k, idx in enumerate([2, 5, 8, 11]): m.enc[idx].register_forward_hook(hook(f"enc{k+1}"))
for k, idx in enumerate([4, 9, 14, 16]): m.dec[idx].register_forward_hook(hook(f"dec{k+1}"))
with torch.no_grad():
    h = m.fc(m.enc(x[:, None])); mu, lv = m.mu(h)[0].numpy(), m.lv(h)[0].numpy()
    z = torch.tensor(mu)[None]
    lines = torch.nn.functional.softplus(m.dec(m.dfc(z).view(-1, 128, 64)))[0, 0].numpy()
    coef = m.base(z)[0].numpy(); base = (torch.tensor(coef) @ CHEB).numpy()
sig = np.exp(0.5 * lv)

def clean_ax(ax, keep_x=False):
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    ax.set_yticks([])
    if not keep_x: ax.spines["bottom"].set_visible(False); ax.set_xticks([])
    ax.set_facecolor("white")

def spec(y, name, color=INK, lw=1.2, w=6, h=2.2, xl=False, extra=None):
    fig, ax = plt.subplots(figsize=(w, h)); ax.plot(WL, y, color=color, lw=lw)
    if extra: extra(ax)
    clean_ax(ax, xl)
    if xl: ax.set_xlabel("Wavelength (nm)", fontsize=12, color=MUTED); ax.tick_params(colors=MUTED, labelsize=11)
    fig.savefig(OUT + name, dpi=220, bbox_inches="tight", transparent=False, facecolor="white"); plt.close(fig)

# step 1: input
spec(te["Xn"][i], "s1_input.png", color="#4A5568", lw=0.9, w=7, h=2.6, xl=True)
spec(te["Xn"][i], "mini_input.png", color="#4A5568", lw=0.8, w=3, h=1.2)

# step 2: encoder feature maps (channels x length), shrinking length, growing channels
ENC_SZ = {1: (3.0, 0.55), 2: (2.3, 0.85), 3: (1.6, 1.15), 4: (1.0, 1.5)}
DEC_SZ = {1: (1.6, 1.15), 2: (2.3, 0.85), 3: (3.0, 0.55), 4: (3.6, 0.35)}
def fmap(a, size, cmap, name):
    a = (a - a.min(1, keepdims=True)) / (np.ptp(a, 1, keepdims=True) + 1e-9)
    fig = plt.figure(figsize=size); ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(a, aspect="auto", cmap=cmap, interpolation="nearest"); ax.axis("off")
    fig.savefig(OUT + name, dpi=250); plt.close(fig)
for k in range(1, 5): fmap(acts[f"enc{k}"], ENC_SZ[k], "Blues", f"s2_enc{k}.png")

# step 3: mu and sigma for each of the 16 latent numbers
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(np.arange(16), mu, color=BLUE, width=0.65)
ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(np.arange(16)); ax.set_xticklabels([f"z{j+1}" for j in range(16)], fontsize=10, color=MUTED)
ax.tick_params(axis="y", colors=MUTED, labelsize=10)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.set_ylabel("value", color=MUTED, fontsize=11)
fig.savefig(OUT + "s3_latent.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
fig, ax = plt.subplots(figsize=(3, 1.2)); ax.bar(np.arange(16), mu, color=BLUE, width=0.7); ax.axis("off")
fig.savefig(OUT + "mini_latent.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
# gaussian picture for one latent number
g = np.linspace(-4, 4, 400); m0, s0 = 1.2, 0.55  # schematic values for illustration
fig, ax = plt.subplots(figsize=(4.2, 2.4))
ax.plot(g, np.exp(-0.5 * g ** 2), color=MUTED, lw=1.5, ls="--", label="prior N(0, 1)")
p = np.exp(-0.5 * ((g - m0) / s0) ** 2); ax.fill_between(g, p, color=BLUE, alpha=0.25); ax.plot(g, p, color=BLUE, lw=2, label="q(z | x)")
ax.axvline(m0, color=BLUE, lw=1); ax.annotate("μ", (m0, 1.04), ha="center", color=BLUE, fontsize=13)
ax.annotate("", xy=(m0 + s0, 0.6), xytext=(m0, 0.6), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=2))
ax.text(m0 + s0 + 0.2, 0.58, "σ", color=ORANGE, ha="left", fontsize=13)
ax.plot([m0 + 0.8 * s0], [0], "o", color=ORANGE, ms=9, clip_on=False)
ax.annotate("sample z", xy=(m0 + 0.8 * s0, 0.02), xytext=(2.6, 0.32), color=ORANGE, fontsize=10, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1))
clean_ax(ax, True); ax.set_xticks([-3, 0, 3]); ax.tick_params(colors=MUTED, labelsize=10); ax.set_ylim(0, 1.18)
ax.legend(frameon=False, fontsize=10, loc="upper left")
fig.savefig(OUT + "s3_gauss.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("mean sigma", float(sig.mean()))

# step 4: line decoder feature maps (growing length) and output
for k in range(1, 5): fmap(acts[f"dec{k}"], DEC_SZ[k], "Oranges", f"s4_dec{k}.png")
spec(lines, "s4_lines.png", color=ORANGE, lw=1.4, w=7, h=2.4, xl=True)
spec(lines, "mini_lines.png", color=ORANGE, lw=1.1, w=3, h=1.2)

# step 5: continuum decoder: coefficients, weighted Chebyshev terms, baseline
fig, ax = plt.subplots(figsize=(4.2, 2.4)); lim = np.abs(coef[1:]).max() * 1.35
ax.bar(np.arange(16), np.clip(coef, -lim, lim), color=["#0E1A2B"] + ["#5F6670"] * 15, width=0.65); ax.axhline(0, color=MUTED, lw=1); ax.set_ylim(-lim, lim)
ax.text(0.6, lim * 0.82, f"c0 = {coef[0]:.2f} (overall level, bar cut off)", fontsize=9, color=INK)
ax.set_xticks(np.arange(0, 16, 3)); ax.set_xticklabels([f"c{j}" for j in range(0, 16, 3)], fontsize=10, color=MUTED); ax.tick_params(axis="y", colors=MUTED, labelsize=10)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(OUT + "s5_coef.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
fig, ax = plt.subplots(figsize=(4.2, 2.4)); C = CHEB.numpy()
for j, col in zip(range(5), ["#0E1A2B", "#2A78D6", "#7DB3F0", "#1BAF7A", "#EDA100"]):
    ax.plot(WL, C[j], color=col, lw=1.6, label=f"T{j}")
clean_ax(ax); ax.legend(frameon=False, fontsize=9, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.3))
fig.savefig(OUT + "s5_basis.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
spec(te["Xn"][i], "s5_base.png", color="#C3CAD3", lw=0.8, w=7, h=2.4, xl=True, extra=lambda ax: ax.plot(WL, base, color=INK, lw=2.5))
spec(base, "mini_base.png", color=INK, lw=2, w=3, h=1.2, extra=lambda ax: ax.set_ylim(te["Xn"][i].min(), te["Xn"][i].max()))

# step 6: sum vs ground truth, zoom on H/D
truth = te["Ln"][i] + te["Bn"][i]
def ex6(ax):
    ax.plot(WL, truth, color=INK, lw=2.4, label="ground truth"); ax.plot(WL, lines + base, color=GOLD, lw=1.6, ls="--", label="L̂ + B̂")
    ax.legend(frameon=False, fontsize=11)
fig, axs = plt.subplots(1, 2, figsize=(10, 2.8), gridspec_kw={"width_ratios": [2, 1]})
for ax, lim in zip(axs, [(640, 675), (655.5, 657.0)]):
    msk = (WL >= lim[0]) & (WL <= lim[1])
    ax.plot(WL[msk], truth[msk], color=INK, lw=2.4, label="ground truth"); ax.plot(WL[msk], (lines + base)[msk], color=GOLD, lw=1.8, ls="--", label="L̂ + B̂ (model)")
    clean_ax(ax, True); ax.tick_params(colors=MUTED, labelsize=10); ax.set_xlabel("Wavelength (nm)", fontsize=11, color=MUTED)
axs[0].legend(frameon=False, fontsize=11, loc="upper left"); axs[1].set_title("zoom: Hα / Dα", fontsize=11, color=MUTED)
fig.savefig(OUT + "s6_sum.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
spec(lines + base, "mini_sum.png", color=GOLD, lw=1.0, w=3, h=1.2)

# variants: loss weight mask over a spectrum
fig, ax = plt.subplots(figsize=(7, 2.3)); ax.plot(WL, te["Ln"][i], color=INK, lw=1.2)
ax.axvspan(655.3, 657.1, color=GOLD, alpha=0.35); ax.text(656.2, te["Ln"][i].max() * 1.05, "weight × 10", ha="center", color="#8A5D00", fontsize=12, fontweight="bold")
clean_ax(ax, True); ax.tick_params(colors=MUTED, labelsize=10); ax.set_xlabel("Wavelength (nm)", fontsize=11, color=MUTED); ax.set_ylim(top=te["Ln"][i].max() * 1.2)
fig.savefig(OUT + "v_mask.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

import json
from PIL import Image
json.dump({f: Image.open(OUT + f).size for f in sorted(os.listdir(OUT)) if f.endswith(".png")}, open(OUT + "sizes.json", "w"))
print("sample", i, "D frac", float(te["dfrac"][i]), "mu", np.round(mu, 2).tolist())
