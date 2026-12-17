"""DDPM from scratch on two variables, to show every equation at work.

Data: two columns of the real TRAIN frauds, standardised.

Forward process (fixed, no learning):
    q(x_t | x_0) = N( sqrt(abar_t) x_0 , (1 - abar_t) I ),   abar_t = prod_{s<=t} (1 - beta_s)
Training: draw t and eps ~ N(0, I), build x_t, and teach a small MLP eps_theta
to recover eps:   L = E || eps - eps_theta(x_t, t) ||^2           (Ho et al., 2020)
Reverse process (sampling), from x_T ~ N(0, I):
    x_{t-1} = 1/sqrt(alpha_t) * ( x_t - beta_t / sqrt(1 - abar_t) * eps_theta(x_t, t) ) + sigma_t z
with sigma_t^2 = beta_t (1 - abar_{t-1}) / (1 - abar_t).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def make_betas(T: int, schedule: str = "linear") -> np.ndarray:
    if schedule == "linear":            # Ho et al. 2020, rescaled to T steps
        scale = 1000 / T
        return np.linspace(scale * 1e-4, min(scale * 0.02, 0.999), T)
    if schedule == "cosine":            # Nichol and Dhariwal 2021
        s = 0.008
        f = np.cos(((np.arange(T + 1) / T) + s) / (1 + s) * np.pi / 2) ** 2
        abar = f / f[0]
        return np.clip(1 - abar[1:] / abar[:-1], 1e-5, 0.999)
    raise ValueError(schedule)


class EpsMLP(nn.Module):
    def __init__(self, T: int, hidden: int = 128):
        super().__init__()
        self.T = T
        self.net = nn.Sequential(nn.Linear(2 + 16, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                                 nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, x, t):
        freqs = torch.arange(8, dtype=torch.float32)
        ang = (t.float() / self.T)[:, None] * (2.0 ** freqs)[None] * np.pi
        return self.net(torch.cat([x, torch.sin(ang), torch.cos(ang)], dim=1))


class ToyDDPM:
    def __init__(self, T: int = 200, schedule: str = "linear", n_iter: int = 6000, seed: int = 0):
        self.T, self.schedule, self.n_iter, self.seed = T, schedule, n_iter, seed
        self.betas = make_betas(T, schedule)
        self.alphas = 1 - self.betas
        self.abar = np.cumprod(self.alphas)

    def q_sample(self, x0: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        """Forward process in closed form: jump straight from x_0 to x_t."""
        return np.sqrt(self.abar[t]) * x0 + np.sqrt(1 - self.abar[t]) * rng.standard_normal(x0.shape)

    def fit(self, x: np.ndarray) -> "ToyDDPM":
        torch.manual_seed(self.seed)
        self.mu, self.sd = x.mean(0), x.std(0)
        x = torch.tensor((x - self.mu) / self.sd, dtype=torch.float32)
        abar = torch.tensor(self.abar, dtype=torch.float32)
        self.model = EpsMLP(self.T)
        opt = torch.optim.Adam(self.model.parameters(), lr=2e-3)
        self.losses = []
        for it in range(self.n_iter):
            idx = torch.randint(0, len(x), (512,))
            x0 = x[idx]
            t = torch.randint(0, self.T, (512,))
            eps = torch.randn_like(x0)
            xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * eps
            loss = ((self.model(xt, t) - eps) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 50 == 0:
                self.losses.append(float(loss.detach()))
        return self

    @torch.no_grad()
    def sample(self, n: int, return_path: bool = False):
        g = torch.Generator().manual_seed(self.seed + 1)
        x = torch.randn((n, 2), generator=g)
        path = {self.T: x.numpy().copy()}
        for t in range(self.T - 1, -1, -1):
            eps = self.model(x, torch.full((n,), t))
            a, ab, b = self.alphas[t], self.abar[t], self.betas[t]
            mean = (x - b / np.sqrt(1 - ab) * eps) / np.sqrt(a)
            if t > 0:
                var = b * (1 - self.abar[t - 1]) / (1 - ab)
                x = mean + np.sqrt(var) * torch.randn((n, 2), generator=g)
            else:
                x = mean
            if return_path and t in {int(self.T * f) for f in (0.75, 0.5, 0.25)} | {0}:
                path[t] = x.numpy().copy()
        out = x.numpy() * self.sd + self.mu
        if return_path:
            return out, {k: v * self.sd + self.mu for k, v in path.items()}
        return out


def sliced_wasserstein(a: np.ndarray, b: np.ndarray, n_proj: int = 200, seed: int = 0) -> float:
    """Average 1D Wasserstein distance over random projections (standardised space)."""
    rng = np.random.default_rng(seed)
    mu, sd = b.mean(0), b.std(0)
    a, b = (a - mu) / sd, (b - mu) / sd
    n = min(len(a), len(b))
    a = a[rng.choice(len(a), n, replace=False)]
    b = b[rng.choice(len(b), n, replace=False)]
    dirs = rng.standard_normal((n_proj, 2))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return float(np.mean([np.mean(np.abs(np.sort(a @ d) - np.sort(b @ d))) for d in dirs]))
