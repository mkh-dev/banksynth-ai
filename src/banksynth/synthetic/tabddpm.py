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


class MultinomialTabDDPM(TabDDPM):
    """TabDDPM as in the paper: Gaussian diffusion for numeric columns and
    MULTINOMIAL diffusion (Hoogeboom et al., 2021) for categorical columns.

    For a column with K categories and one-hot x_0:
        q(x_t | x_0)          = Cat( abar_t x_0 + (1 - abar_t) / K )
        q(x_{t-1} | x_t, x_0) ∝ [alpha_t x_t + (1 - alpha_t)/K] ⊙ [abar_{t-1} x_0 + (1 - abar_{t-1})/K]
    The network predicts the Gaussian noise of the numeric part and the logits of
    x_0 for every categorical column; p(x_{t-1}|x_t) = q(x_{t-1} | x_t, softmax(logits)).
    Loss = MSE(noise) + mean over columns of KL(q || p)  (cross-entropy at t = 0),
    as in Kotelnikov et al. (2023).
    """

    def _split_cat(self):
        """(start, end) slices of each categorical block after the numeric columns."""
        k, out = len(self.numeric), []
        for col in self.categorical:
            m = len(self.levels[col])
            out.append((k, k + m))
            k += m
        return out

    @staticmethod
    def _posterior(xt, x0p, a_t, ab_prev, K):
        """q(x_{t-1} | x_t, x_0) for one block; x0p can be a probability vector."""
        p = (a_t * xt + (1 - a_t) / K) * (ab_prev * x0p + (1 - ab_prev) / K)
        return p / p.sum(1, keepdim=True)

    def fit(self, df: pd.DataFrame) -> "MultinomialTabDDPM":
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
        n_num = len(self.numeric)
        x[:, n_num:] = (x[:, n_num:] + 1) / 2                  # categorical blocks back to {0, 1}
        self.d = x.shape[1]
        blocks = self._split_cat()
        ab = torch.tensor(cosine_alpha_bar(self.T), dtype=torch.float32, device=self.device)
        self.alpha_bar = ab
        alphas = torch.cat([ab[:1], ab[1:] / ab[:-1]])
        self.model = Denoiser(self.d, self.hidden).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1 - i / self.n_iter)
        g = torch.Generator(device="cpu").manual_seed(self.seed)

        t0 = time.perf_counter()
        self.model.train()
        B = self.batch_size
        for it in range(self.n_iter):
            idx = torch.randint(0, len(x), (B,), generator=g)
            x0 = x[idx]
            t = torch.randint(0, self.T, (B,), generator=g)
            a_bar = ab[t][:, None]
            inp = torch.empty_like(x0)
            eps = torch.randn((B, n_num), generator=g)
            inp[:, :n_num] = a_bar.sqrt() * x0[:, :n_num] + (1 - a_bar).sqrt() * eps
            for s, e in blocks:                                   # sample x_t ~ q(x_t | x_0)
                K = e - s
                probs = a_bar * x0[:, s:e] + (1 - a_bar) / K
                draw = torch.multinomial(probs, 1, generator=g).squeeze(1)
                inp[:, s:e] = torch.nn.functional.one_hot(draw, K).float()
            out = self.model(inp, t)
            loss_num = ((out[:, :n_num] - eps) ** 2).mean() if n_num else torch.tensor(0.0)
            a_t = alphas[t][:, None]
            ab_prev = torch.where(t > 0, ab[(t - 1).clamp(min=0)], torch.ones_like(ab[t]))[:, None]
            loss_cat = 0.0
            for s, e in blocks:
                K = e - s
                x0_hat = torch.softmax(out[:, s:e], dim=1)
                q_post = self._posterior(inp[:, s:e], x0[:, s:e], a_t, ab_prev, K)
                p_post = self._posterior(inp[:, s:e], x0_hat, a_t, ab_prev, K)
                kl = (q_post * (torch.log(q_post.clamp(min=1e-12)) - torch.log(p_post.clamp(min=1e-12)))).sum(1)
                nll = -(x0[:, s:e] * torch.log(x0_hat.clamp(min=1e-12))).sum(1)   # t = 0: decoder term
                loss_cat = loss_cat + torch.where(t == 0, nll, kl).mean()
            loss = loss_num + loss_cat / max(len(blocks), 1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if it % 100 == 0:
                self.loss_history.append(float(loss.detach()))
            if self.verbose and it % 2000 == 0:
                print(f"  tabddpm-mn it={it:6d} loss={float(loss):.4f} ({time.perf_counter() - t0:.0f}s)")
        self.fit_seconds = time.perf_counter() - t0
        return self

    @torch.no_grad()
    def sample(self, n: int, steps: int | None = None, seed: int | None = None) -> pd.DataFrame:
        self.model.eval()
        g = torch.Generator(device="cpu").manual_seed(self.seed if seed is None else seed)
        steps = steps or self.T
        ts = np.linspace(self.T - 1, 0, steps).round().astype(int)
        ab = self.alpha_bar
        n_num = len(self.numeric)
        blocks = self._split_cat()
        chunks = []
        for start in range(0, n, 8192):
            m = min(8192, n - start)
            x = torch.empty((m, self.d))
            x[:, :n_num] = torch.randn((m, n_num), generator=g)
            for s, e in blocks:                                    # x_T: uniform categories
                K = e - s
                draw = torch.randint(0, K, (m,), generator=g)
                x[:, s:e] = torch.nn.functional.one_hot(draw, K).float()
            for i, t in enumerate(ts):
                out = self.model(x, torch.full((m,), int(t)))
                a_t = ab[t]
                last = i + 1 == len(ts)
                a_prev = torch.tensor(1.0) if last else ab[ts[i + 1]]
                # numeric part: same DDPM step as the Gaussian model
                eps = out[:, :n_num]
                x0 = ((x[:, :n_num] - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-6, 6)
                if not last:
                    beta = 1 - a_t / a_prev
                    mean = (a_prev.sqrt() * beta / (1 - a_t)) * x0 + ((1 - beta).sqrt() * (1 - a_prev) / (1 - a_t)) * x[:, :n_num]
                    var = beta * (1 - a_prev) / (1 - a_t)
                    new_num = mean + var.clamp(min=1e-20).sqrt() * torch.randn((m, n_num), generator=g)
                else:
                    new_num = x0
                # categorical part: sample from q(x_prev | x_t, x0_hat) over the stride
                new = torch.empty_like(x)
                new[:, :n_num] = new_num
                for s, e in blocks:
                    K = e - s
                    x0_hat = torch.softmax(out[:, s:e], dim=1)
                    probs = x0_hat if last else self._posterior(x[:, s:e], x0_hat, a_t / a_prev, a_prev, K)
                    draw = torch.multinomial(probs, 1, generator=g).squeeze(1)
                    new[:, s:e] = torch.nn.functional.one_hot(draw, K).float()
                x = new
            z = x.numpy().copy()
            z[:, n_num:] = z[:, n_num:] * 2 - 1
            chunks.append(z)
        return self._decode(np.concatenate(chunks))
