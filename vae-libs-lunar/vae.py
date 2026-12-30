"""Dual-decoder 1-D convolutional VAE for LIBS spectra.

Encoder q(z|x) -> z (Gaussian, reparameterised)
Decoder A: line (emission) spectrum, softplus output (non-negative)
Decoder B: continuum as a 16-term Chebyshev series (smooth by construction)
Loss = MSE(lines) + MSE(continuum) + beta * KL(q(z|x) || N(0, I))
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "outputs"); os.makedirs(OUTDIR, exist_ok=True)
import sys, time, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(max(1, os.cpu_count() or 1))
torch.manual_seed(0)
N = 1024
NCHEB = 16
xg = np.linspace(-1, 1, N)
CHEB = torch.tensor(np.stack([np.polynomial.chebyshev.chebval(xg, np.eye(NCHEB)[k]) for k in range(NCHEB)]), dtype=torch.float32)


def load(name):
    d = np.load(f"{OUTDIR}/{name}.npz")
    X = d["X"]; s = np.percentile(X, 99.5, axis=1, keepdims=True)
    return {k: d[k] for k in d.files} | {"Xn": X / s, "Ln": d["L"] / s, "Bn": d["B"] / s, "s": s}


class VAE(nn.Module):
    def __init__(self, zdim=16):
        super().__init__()
        ch = [1, 32, 64, 96, 128]
        enc = []
        for a, b, k in zip(ch[:-1], ch[1:], [9, 7, 5, 5]):
            enc += [nn.Conv1d(a, b, k, 2, k // 2), nn.BatchNorm1d(b), nn.GELU()]
        self.enc = nn.Sequential(*enc)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 64, 256), nn.GELU())
        self.mu, self.lv = nn.Linear(256, zdim), nn.Linear(256, zdim)
        self.dfc = nn.Sequential(nn.Linear(zdim, 256), nn.GELU(), nn.Linear(256, 128 * 64), nn.GELU())
        dec = []
        for a, b, k in zip(ch[::-1][:-2], ch[::-1][1:-1], [5, 5, 7]):
            dec += [nn.ConvTranspose1d(a, b, 4, 2, 1), nn.BatchNorm1d(b), nn.GELU(), nn.Conv1d(b, b, k, 1, k // 2), nn.GELU()]
        dec += [nn.ConvTranspose1d(32, 16, 4, 2, 1), nn.GELU(), nn.Conv1d(16, 1, 9, 1, 4)]
        self.dec = nn.Sequential(*dec)
        self.base = nn.Sequential(nn.Linear(zdim, 64), nn.GELU(), nn.Linear(64, NCHEB))

    def forward(self, x, sample=True):
        h = self.fc(self.enc(x[:, None]))
        mu, lv = self.mu(h), self.lv(h).clamp(-10, 5)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if sample else mu
        lines = F.softplus(self.dec(self.dfc(z).view(-1, 128, 64)))[:, 0]
        base = self.base(z) @ CHEB
        return lines, base, mu, lv


def train(zdim, beta, epochs, tag, w_hd=1.0):
    tr, va = load("train"), load("val")
    T = lambda d, k: torch.tensor(d[k], dtype=torch.float32)
    Xt, Lt, Bt = T(tr, "Xn"), T(tr, "Ln"), T(tr, "Bn")
    Xv, Lv, Bv = T(va, "Xn"), T(va, "Ln"), T(va, "Bn")
    m = VAE(zdim); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(Xt) // 128))
    hist = []
    wl = np.linspace(640.0, 675.0, N)
    W = torch.tensor(np.where((wl > 655.3) & (wl < 657.1), w_hd, 1.0), dtype=torch.float32)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt)); t0 = time.time()
        for i in range(0, len(Xt) - 127, 128):
            idx = perm[i:i + 128]
            l, b, mu, lv = m(Xt[idx])
            rec = torch.sum(W * (l - Lt[idx]) ** 2) / len(idx) + F.mse_loss(b, Bt[idx], reduction="sum") / len(idx)
            kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(idx)
            loss = rec + beta * kl
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            l, b, mu, lv = m(Xv, sample=False)
            vrec = (F.mse_loss(l, Lv) + F.mse_loss(b, Bv)).item()
            vkl = (-0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(Xv)).item()
        hist.append({"epoch": ep + 1, "train_loss": loss.item(), "val_mse": vrec, "val_kl": vkl})
        print(tag, hist[-1], f"{time.time()-t0:.0f}s", flush=True)
    torch.save(m.state_dict(), f"{OUTDIR}/{tag}.pt")
    json.dump(hist, open(f"{OUTDIR}/{tag}_hist.json", "w"))


if __name__ == "__main__":
    zdim, beta, epochs, tag = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    w = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    train(zdim, beta, epochs, tag, w)
