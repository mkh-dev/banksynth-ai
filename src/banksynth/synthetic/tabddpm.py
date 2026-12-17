"""A compact TabDDPM-style diffusion model for mixed tabular data, in PyTorch.

Design (after Kotelnikov et al., 2023, "TabDDPM: Modelling Tabular Data with
Diffusion Models"), simplified so it fits in one readable file:

- numeric columns -> QuantileTransformer to a standard normal (handles the
  heavy tails and the -1 "missing" spikes of BAF);
- categorical columns -> one-hot vectors, mapped to {-1, +1};
- one Gaussian DDPM over the concatenated vector, with an MLP denoiser that
  predicts the noise epsilon from (x_t, t);
- sampling: ancestral DDPM over T steps, or a strided DDIM-like schedule with
  fewer steps (ablation); categories are read back with an argmax per block.

Difference with the paper: TabDDPM uses a *multinomial* diffusion for the
categorical columns. Here the categories are diffused in the Gaussian space of
their one-hot encoding (a common simplification). This is stated in the report.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from torch import nn


def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class Denoiser(nn.Module):
    """MLP that predicts the added noise from the noisy row and the time step."""

    def __init__(self, d_in: int, hidden: tuple[int, ...] = (512, 1024, 1024, 512), t_dim: int = 128):
        super().__init__()
        self.t_dim = t_dim
        self.t_proj = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.x_proj = nn.Linear(d_in, t_dim)
        layers, prev = [], t_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.SiLU(), nn.Dropout(0.0)]
            prev = h
        layers.append(nn.Linear(prev, d_in))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(self.x_proj(x) + self.t_proj(_timestep_embedding(t, self.t_dim)))


def cosine_alpha_bar(T: int, s: float = 0.008) -> np.ndarray:
    """Cumulative signal rate of the cosine schedule (Nichol and Dhariwal, 2021)."""
    steps = np.arange(T + 1) / T
    f = np.cos((steps + s) / (1 + s) * np.pi / 2) ** 2
    return np.clip(f[1:] / f[0], 1e-5, 1.0)


class TabDDPM:
    """fit(df) then sample(n). Columns listed in `categorical` are one-hot encoded."""

    def __init__(self, categorical: list[str], T: int = 1000, n_iter: int = 10_000,
                 batch_size: int = 1024, lr: float = 1e-3, hidden=(512, 1024, 1024, 512),
                 seed: int = 0, device: str | None = None, verbose: bool = False):
        self.categorical, self.T, self.n_iter = list(categorical), T, n_iter
        self.batch_size, self.lr, self.hidden, self.seed = batch_size, lr, hidden, seed
        self.device = device or "cpu"  # MPS is not faster for this small MLP
        self.verbose = verbose
        self.loss_history: list[float] = []

    # ---------- encoding ----------
    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.numeric:
            parts.append(self.qt.transform(df[self.numeric].to_numpy(dtype=float)))
        for col in self.categorical:
            onehot = (df[col].astype(str).to_numpy()[:, None] == np.array(self.levels[col])[None]).astype(float)
            parts.append(onehot * 2 - 1)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def _decode(self, z: np.ndarray) -> pd.DataFrame:
        out, k = {}, 0
        if self.numeric:
            n = len(self.numeric)
            num = self.qt.inverse_transform(np.clip(z[:, :n], -5.2, 5.2))
            for i, col in enumerate(self.numeric):
                out[col] = num[:, i]
            k = n
        for col in self.categorical:
            m = len(self.levels[col])
            out[col] = np.array(self.levels[col])[z[:, k:k + m].argmax(1)]
            k += m
        return pd.DataFrame(out)[self.columns]

    # ---------- training ----------
    def fit(self, df: pd.DataFrame) -> "TabDDPM":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.columns = list(df.columns)
        self.numeric = [c for c in df.columns if c not in self.categorical]
        self.levels = {c: sorted(df[c].astype(str).unique().tolist()) for c in self.categorical}
        if self.numeric:
            self.qt = QuantileTransformer(output_distribution="normal",
                                          n_quantiles=min(1000, len(df)), random_state=self.seed)
            self.qt.fit(df[self.numeric].to_numpy(dtype=float))
        x = torch.tensor(self._encode(df), device=self.device)
        self.d = x.shape[1]

        ab = torch.tensor(cosine_alpha_bar(self.T), dtype=torch.float32, device=self.device)
        self.alpha_bar = ab
        self.model = Denoiser(self.d, self.hidden).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1 - i / self.n_iter)
        g = torch.Generator(device="cpu").manual_seed(self.seed)

        t0 = time.perf_counter()
        self.model.train()
        for it in range(self.n_iter):
            idx = torch.randint(0, len(x), (self.batch_size,), generator=g)
            x0 = x[idx]
            t = torch.randint(0, self.T, (self.batch_size,), generator=g).to(self.device)
            eps = torch.randn(x0.shape, generator=g).to(self.device)
            a = ab[t][:, None]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
            loss = ((self.model(xt, t) - eps) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if it % 100 == 0:
                self.loss_history.append(float(loss.detach()))
            if self.verbose and it % 2000 == 0:
                print(f"  tabddpm it={it:6d} loss={float(loss):.4f} ({time.perf_counter() - t0:.0f}s)")
        self.fit_seconds = time.perf_counter() - t0
        return self

    # ---------- sampling ----------
    @torch.no_grad()
    def sample(self, n: int, steps: int | None = None, seed: int | None = None) -> pd.DataFrame:
        """DDPM ancestral sampling over `steps` evenly spaced time steps (default: all T)."""
        self.model.eval()
        g = torch.Generator(device="cpu").manual_seed(self.seed if seed is None else seed)
        steps = steps or self.T
        ts = np.linspace(self.T - 1, 0, steps).round().astype(int)
        ab = self.alpha_bar
        chunks = []
        for start in range(0, n, 8192):
            m = min(8192, n - start)
            x = torch.randn((m, self.d), generator=g).to(self.device)
            for i, t in enumerate(ts):
                a_t = ab[t]
                a_prev = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=self.device)
                eps = self.model(x, torch.full((m,), int(t), device=self.device))
                x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-6, 6)
                if i + 1 < len(ts):
                    beta = 1 - a_t / a_prev                       # effective beta for the stride
                    mean = (a_prev.sqrt() * beta / (1 - a_t)) * x0 + \
                           ((1 - beta).sqrt() * (1 - a_prev) / (1 - a_t)) * x
                    var = beta * (1 - a_prev) / (1 - a_t)
                    x = mean + var.clamp(min=1e-20).sqrt() * torch.randn(x.shape, generator=g).to(self.device)
                else:
                    x = x0
            chunks.append(x.cpu().numpy())
        return self._decode(np.concatenate(chunks))
