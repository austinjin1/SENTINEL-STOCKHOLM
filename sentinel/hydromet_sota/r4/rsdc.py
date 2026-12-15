# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R-SDc: the Siddik et al. (2026, J. Hydrol. 666:134780, §2.3) stream-temperature LSTM, re-run in the common schema
(round-4 amendment §4; the stamped text and ``docs/plans/round4/M6_round4_rsdc_fidelity.md``).

Published recipe, kept exactly:
* two stacked LSTM layers, 64 hidden units each; a 365-day window predicting day 365;
* static attributes concatenated with the LSTM's latent representation (Kratzert et al. 2019 style), then a single
  linear output neuron;
* dropout 0.5 between the LSTM layers and before the output layer;
* Adam, initial learning rate 1e-4, batch 48, MSE loss; the final state after the fixed schedule is kept (no early
  stopping); about 20 % of the training basins held out for internal validation (monitoring only); fixed seeds.

Common-schema deviations (amendment §4 (a)–(i)), as implemented here:
* (a)/(c) site-cell gridMET dynamics: tmax, tmin, precipitation, shortwave radiation, and vapour pressure derived
  from specific humidity and the elevation pressure, e = q·P / (0.622 + 0.378·q) (kPa);
* (b) no SWE channel; (d) the 40 RiverATLAS statics (log1p on the heavy-tailed ones, ``r3.train.static_matrix``);
* (e) the fold's clean-stop log Q-hat in place of simulated streamflow;
* (f) a fixed number of gradient steps (986,400 at batch 48; the paper's 100 epochs over 216 basins × 2,192 days);
  windows drawn uniformly, with replacement, from the fold's training windows;
* (h) internal validation: 20 % of the fold's training basin groups (seed 0), excluded from fitting;
* (i) inputs, statics and the target standardised on the fold's fitted locations (the round-3 R-TDc convention);
* (j) 7-DADMax, which the paper does not model (lead ruling 02, row dfe1a5570373): PRIMARY = the same recipe trained
  directly on the 7-DADMax target (a separate model: identical architecture, window, dropout, optimiser, batch and
  step count, matched seeds); the derived form (trailing 7-day mean of the predicted daily mean plus the frozen
  monthly offset, the Pc rule) is a descriptive sensitivity only.

Training is resumable: the checkpoint carries the weights, the optimiser, the step, the numpy sampler state and the
torch RNG state, so a resumed run is bit-identical to an uninterrupted one on the same device (test M-4).
"""

from __future__ import annotations

import dataclasses

import numpy as np

WINDOW = 365
HIDDEN = 64
LAYERS = 2
DROPOUT = 0.5
LR = 1e-4
BATCH = 48
STEPS = 986_400          # 100 x ceil(216 * 2192 / 48), amendment §4 (f)
DYN = ("tmax_c", "tmin_c", "precip_mm", "srad_wm2", "vp_kpa", "qhat_log")
TARGETS = {"tw": "temp_c_mean", "d7": "temp_c_7dadm"}     # one model per target (ruling 02)


def vapour_pressure_kpa(sph_kgkg: np.ndarray, elev_m: np.ndarray) -> np.ndarray:
    from ...models.hydromet.physics import pressure_atm_from_elevation

    p_kpa = pressure_atm_from_elevation(np.asarray(elev_m, "float64")) * 101.325
    q = np.asarray(sph_kgkg, "float64")
    return q * p_kpa[:, None] / (0.622 + 0.378 * q)


def dynamic_inputs(forc: np.ndarray, elev_m: np.ndarray, qhat_log: np.ndarray) -> np.ndarray:
    """(S, T, 6) in ``DYN`` order from the schema forcing (``FORCING_VARS`` order) and the fold's log Q-hat."""
    from ...models.hydromet.data import FORCING_VARS

    fi = FORCING_VARS.index
    vp = vapour_pressure_kpa(forc[:, :, fi("sph_kgkg")], elev_m)
    return np.stack([forc[:, :, fi("tmax_c")], forc[:, :, fi("tmin_c")], forc[:, :, fi("precip_mm")],
                     forc[:, :, fi("srad_wm2")], vp, np.asarray(qhat_log, "float64")], axis=-1).astype("float32")


@dataclasses.dataclass
class Norm:
    dyn_mean: np.ndarray
    dyn_std: np.ndarray
    st_mean: np.ndarray
    st_std: np.ndarray
    y_mean: float
    y_std: float

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in dataclasses.asdict(self).items()}


def fit_norm(dyn: np.ndarray, st: np.ndarray, y: np.ndarray, idx) -> Norm:
    idx = np.asarray(idx, int)
    d = dyn[idx].reshape(-1, dyn.shape[-1]).astype("float64")
    dm, ds = np.nanmean(d, 0), np.nanstd(d, 0)
    sm, ss = np.nanmean(st[idx], 0), np.nanstd(st[idx], 0)
    yy = y[idx][np.isfinite(y[idx])]
    return Norm(dm, np.where(ds > 0, ds, 1.0), np.nan_to_num(sm), np.where(np.isfinite(ss) & (ss > 0), ss, 1.0),
                float(yy.mean()), float(yy.std()))


def apply_norm(dyn, st, n: Norm):
    x = (dyn - n.dyn_mean) / n.dyn_std
    s = (st - n.st_mean) / n.st_std
    return np.nan_to_num(x, nan=0.0).astype("float32"), np.nan_to_num(s, nan=0.0).astype("float32")


def windows(y: np.ndarray, idx) -> np.ndarray:
    """(n, 2) [location, day] of every finite target day with a full 365-day window inside the frame."""
    idx = np.asarray(idx, int)
    a, t = np.nonzero(np.isfinite(y[idx]))
    keep = t >= WINDOW - 1
    return np.stack([idx[a[keep]], t[keep]], 1)


def build_model(n_dyn: int, n_static: int):
    import torch
    from torch import nn

    class SiddikLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_dyn, HIDDEN, num_layers=LAYERS, dropout=DROPOUT, batch_first=True)
            self.drop = nn.Dropout(DROPOUT)
            self.out = nn.Linear(HIDDEN + n_static, 1)

        def forward(self, x, s):
            h, _ = self.lstm(x)
            z = torch.cat([h[:, -1, :], s], dim=1)
            return self.out(self.drop(z)).squeeze(-1)

    return SiddikLSTM()


def gather(x_all, s_all, pairs, device):
    """Batch tensors: x (B, 365, F) for windows ending at each pair's day, s (B, n_static)."""
    import torch

    loc = torch.as_tensor(pairs[:, 0], device=device)
    t = torch.as_tensor(pairs[:, 1], device=device)
    off = torch.arange(-(WINDOW - 1), 1, device=device)
    return x_all[loc[:, None], t[:, None] + off[None, :]], s_all[loc]


def init_state(seed: int, n_dyn: int, n_static: int, device):
    import torch

    torch.manual_seed(seed)
    model = build_model(n_dyn, n_static).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    return {"model": model, "opt": opt, "step": 0, "rng": np.random.default_rng(seed)}


def save_checkpoint(path, st) -> None:
    import os

    import torch

    tmp = str(path) + ".tmp"
    torch.save({"model": st["model"].state_dict(), "opt": st["opt"].state_dict(), "step": st["step"],
                "rng": st["rng"].bit_generator.state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, st) -> None:
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    st["model"].load_state_dict(ck["model"])
    st["opt"].load_state_dict(ck["opt"])
    st["step"] = int(ck["step"])
    st["rng"].bit_generator.state = ck["rng"]
    torch.set_rng_state(ck["torch_rng"])
    if ck.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["cuda_rng"])


def train(st, x_all, s_all, yz_all, pairs, *, total_steps=STEPS, until_step=None, deadline=None, device="cpu",
          log=None, log_every=10_000):
    """Advance ``st`` to ``until_step`` (default ``total_steps``) or the wall-clock ``deadline``. Returns the step.
    ``yz_all``: (S, T) standardised target tensor; ``pairs``: (n, 2) training windows (numpy)."""
    import time

    import torch

    model, opt = st["model"], st["opt"]
    model.train()
    stop = total_steps if until_step is None else min(until_step, total_steps)
    lossf = torch.nn.MSELoss()
    while st["step"] < stop:
        if deadline is not None and time.time() > deadline:
            break
        b = pairs[st["rng"].integers(0, len(pairs), size=BATCH)]
        x, s = gather(x_all, s_all, b, device)
        y = yz_all[torch.as_tensor(b[:, 0], device=device), torch.as_tensor(b[:, 1], device=device)]
        opt.zero_grad(set_to_none=True)
        loss = lossf(model(x, s), y)
        loss.backward()
        opt.step()
        st["step"] += 1
        if log is not None and st["step"] % log_every == 0:
            log(f"[rsdc] step {st['step']}/{total_steps} loss {float(loss):.4f}")
    return st["step"]


def predict(model, x_all, s_all, locs, n_days: int, device, *, batch: int = 4096) -> np.ndarray:
    """(len(locs), T) standardised predictions for every day with a full window (NaN before day 364)."""
    import torch

    model.eval()
    out = np.full((len(locs), n_days), np.nan, "float32")
    days = np.arange(WINDOW - 1, n_days)
    with torch.no_grad():
        for i, loc in enumerate(np.asarray(locs, int)):
            for c in range(0, len(days), batch):
                tt = days[c:c + batch]
                pairs = np.stack([np.full(len(tt), loc), tt], 1)
                x, s = gather(x_all, s_all, pairs, device)
                out[i, tt] = model(x, s).float().cpu().numpy()
    return out
