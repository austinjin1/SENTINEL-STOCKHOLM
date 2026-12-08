# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 networks (`docs/preregistration/sonde_round3_amendment.md` §3.1, §3.3, §4.2, §4.3).

The building blocks are imported unchanged from the stamped round-v2 code: `StaticNet`, `MaskedMeanNWP`,
`MonotoneQuantileHead`, `CMALHead`.

* :class:`SondeHX`, the candidate.
  - Hindcast: a daily LSTM over 365 d; its state at d − 14 initialises an hourly LSTM over the last 336 h
    (as SONDE-HF C1).
  - Hand-off to a **72-step hourly decoder**. Each forecast hour gets that day's masked-mean NWP embedding, the §5.3
    hourly forcing and the static embedding.
  - Multi-task monotone 19-quantile heads at the five leads, with a learnable diel-persistence anchor.
  - A 7-day daily decoder, started from the hourly decoder's final state, gives the secondary daily mean/min/max
    heads. Ordering is enforced per quantile level.
  - Ablation switches (§3.3): ``hourly_hindcast=False`` (A1), ``hourly_decoder=False`` (A2: a daily-resolution
    decoder with an hour-of-day readout), ``use_nwp=False`` (A4: the no-product vector and zero forcing).
    A3 (single-task) is the same class built with one target.
* :class:`RNHHourly`, the Nearing-style reference (§4.3).
  - Daily hindcast LSTM → learned hand-off (linear for c, tanh-linear for h) → 72-step hourly forecast LSTM over the
    same forecast inputs.
  - One target; CMAL or monotone-quantile head. No hourly hindcast, no multi-task, no anchor.
* :class:`LSTMHourly` (§4.2). One LSTM over 336 hindcast hours then 72 forecast hours.
  - Forecast hours get the forcing and NWP embedding, with the observed WQ channels masked (zero plus flag).
  - One target; monotone-quantile head.

Every output is in each target's standardised space (the hour × month reference climatology of the target hour).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from sentinel.models.sonde_v2.nets import CMALHead, MaskedMeanNWP, MonotoneQuantileHead, StaticNet

from .hx_data import FC_NWP_CHANNELS, H_FC, LEADS_H, N_FC_CH

LEAD_STEPS = [l - 1 for l in LEADS_H]                 # decoder step index of each lead (hour ℓ → step ℓ − 1)
N_Q = 19


def _day_of_step() -> torch.Tensor:
    return torch.arange(H_FC) // 24                    # forecast hour k (0-based) → lead day index 0..2


class _Hindcast(nn.Module):
    """Daily (and optionally hourly) hindcast exactly as SONDE-HF C1: the hourly LSTM starts from the daily state
    at d − 14; the summary is [h_daily(d) ‖ h_hourly]."""

    def __init__(self, n_dyn, n_static, n_huc, n_hourly, hidden_d, hidden_h, use_hourly: bool):
        super().__init__()
        self.static = StaticNet(n_static, n_huc)
        self.daily = nn.LSTM(n_dyn + 32, hidden_d, batch_first=True)
        self.use_hourly = use_hourly and n_hourly > 0
        if self.use_hourly:
            self.h_init = nn.Linear(2 * hidden_d, 2 * hidden_h)
            self.hourly = nn.LSTM(n_hourly, hidden_h, batch_first=True)
            self.no_hourly = nn.Parameter(torch.zeros(hidden_h))
        self.out_dim = hidden_d + (hidden_h if self.use_hourly else 0)

    def forward(self, b: dict, return_cell: bool = False):
        st = self.static(b["x_static"], b["huc"])
        x = b["x_dyn"]
        B, C, _ = x.shape
        xin = torch.cat([x, st[:, None].expand(-1, C, -1)], -1)
        if not self.use_hourly:
            _, (h_d, c_d) = self.daily(xin)
            if return_cell:                                   # R-NH hand-off from [h_T ‖ c_T] (review F3)
                return h_d[-1], c_d[-1], st
            return h_d[-1], st
        _, (h_a, c_a) = self.daily(xin[:, : C - 14])
        _, (h_d, _) = self.daily(xin[:, C - 14:], (h_a, c_a))
        xh = b.get("x_hourly")
        if xh is not None:
            h0, c0 = self.h_init(torch.cat([h_a[-1], c_a[-1]], -1)).chunk(2, -1)
            _, (hh, _) = self.hourly(torch.nan_to_num(xh, nan=0.0), (torch.tanh(h0)[None].contiguous(),
                                                                   c0[None].contiguous()))
            hh = hh[-1]
            has = b.get("has_hourly")
            if has is not None:
                hh = torch.where(has[:, None], hh, self.no_hourly.to(hh.dtype).expand_as(hh))
        else:
            hh = self.no_hourly.to(h_d.dtype).expand(B, -1)
        return torch.cat([h_d[-1], hh], -1), st


def _forecast_inputs(nwp: MaskedMeanNWP, b: dict, st: torch.Tensor, use_nwp: bool) -> torch.Tensor:
    """(B, 72, nwp_d + N_FC_CH + 32): the NWP embedding of each forecast hour's day, the hourly forcing, statics."""
    masks = b["nwp_m"] if use_nwp else [torch.zeros_like(m) for m in b["nwp_m"]]
    e = nwp(b["nwp_x"], masks)                                            # (B, L_days, d)
    e_h = e[:, _day_of_step().to(e.device)]                               # (B, 72, d)
    fc = b["fc_h"]
    if not use_nwp:                                       # A4 (review F6): only the forecast fields and their flag
        keep = torch.ones(fc.shape[-1], device=fc.device, dtype=fc.dtype)
        keep[list(FC_NWP_CHANNELS)] = 0
        fc = fc * keep
    return torch.cat([e_h, fc, st[:, None].expand(-1, H_FC, -1)], -1)


class _DailyHeads(nn.Module):
    """Secondary daily decoder (days 1–7) and ordered mean/min/max quantile heads for the primary variables."""

    def __init__(self, nwp_d: int, hidden_f: int, n_primary: int):
        super().__init__()
        self.n = n_primary
        self.dec = nn.LSTM(nwp_d + 4 + 32, hidden_f, batch_first=True)
        self.head = MonotoneQuantileHead(hidden_f + 32, 3 * n_primary)

    def forward(self, nwp, b, st, state, use_nwp: bool):
        masks = b["nwp_m"] if use_nwp else [torch.zeros_like(m) for m in b["nwp_m"]]
        e = nwp(b["nwp_x"], masks)
        L = e.shape[1]
        z = torch.cat([e, b["x_fdet"][:, :L], st[:, None].expand(-1, L, -1)], -1)
        out, _ = self.dec(z, state)
        q = self.head(torch.cat([out, st[:, None].expand(-1, L, -1)], -1))          # (B, 7, 3n, Q)
        cols = list(q.unbind(2))
        for j in range(self.n):                    # [mean, min, max] per variable; one affine map per variable-day
            m = cols[3 * j]
            cols[3 * j + 1] = torch.sort(m - F.softplus(m - cols[3 * j + 1]), dim=-1).values
            cols[3 * j + 2] = torch.sort(m + F.softplus(cols[3 * j + 2] - m), dim=-1).values
        return torch.stack(cols, 2)


class SondeHX(nn.Module):
    def __init__(self, n_dyn: int, n_static: int, n_huc: int, nwp_fields: list[int], n_hourly: int, n_targets: int,
                 n_primary: int, *, hidden_d: int = 256, hidden_h: int = 128, hidden_f: int = 128, nwp_d: int = 32,
                 dropout: float = 0.2, hourly_hindcast: bool = True, hourly_decoder: bool = True,
                 use_nwp: bool = True, daily_heads: bool = True):
        super().__init__()
        self.V, self.use_nwp, self.hourly_decoder = n_targets, use_nwp, hourly_decoder
        self.hind = _Hindcast(n_dyn, n_static, n_huc, n_hourly, hidden_d, hidden_h, hourly_hindcast)
        self.handoff = nn.Linear(self.hind.out_dim, 2 * hidden_f)
        self.nwp = MaskedMeanNWP(nwp_fields, nwp_d)
        if hourly_decoder:
            self.dec = nn.LSTM(nwp_d + N_FC_CH + 32, hidden_f, batch_first=True)
            self.head = MonotoneQuantileHead(hidden_f + 32, n_targets)
        else:                                       # A2: daily-resolution decoder + hour-of-day readout
            self.dec = nn.LSTM(nwp_d + 4 + 32, hidden_f, batch_first=True)
            self.hod = nn.Embedding(24, 16)
            self.head = MonotoneQuantileHead(hidden_f + 32 + 16, n_targets)
        self.drop = nn.Dropout(dropout)
        self.anchor_w = nn.Parameter(torch.tensor([[0.9 ** (l / 24)] * n_targets for l in LEADS_H]))
        self.daily = _DailyHeads(nwp_d, hidden_f, n_primary) if daily_heads else None

    def forward(self, b: dict) -> dict:
        hcat, st = self.hind(b)
        h0, c0 = self.handoff(hcat).chunk(2, -1)
        state = (torch.tanh(h0)[None].contiguous(), c0[None].contiguous())
        B = hcat.shape[0]
        if self.hourly_decoder:
            z = _forecast_inputs(self.nwp, b, st, self.use_nwp)
            out, (hn, cn) = self.dec(z, state)
            hl = out[:, LEAD_STEPS]                                          # (B, 5, hidden_f)
            feat = torch.cat([self.drop(hl), st[:, None].expand(-1, len(LEADS_H), -1)], -1)
        else:
            masks = b["nwp_m"] if self.use_nwp else [torch.zeros_like(m) for m in b["nwp_m"]]
            e = self.nwp(b["nwp_x"], masks)[:, :3]
            z = torch.cat([e, b["x_fdet"][:, :3], st[:, None].expand(-1, 3, -1)], -1)
            out, (hn, cn) = self.dec(z, state)
            day = torch.tensor([s // 24 for s in LEAD_STEPS], device=out.device)
            hod = torch.tensor([s % 24 for s in LEAD_STEPS], device=out.device)
            feat = torch.cat([self.drop(out[:, day]), st[:, None].expand(-1, len(LEADS_H), -1),
                              self.hod(hod)[None].expand(B, -1, -1)], -1)
        q = self.head(feat)                                                  # (B, 5, V, Q)
        ah = b.get("ah")
        if ah is not None:
            q = q + (self.anchor_w[None] * ah.float())[..., None]
        res = {"qh": q}
        if self.daily is not None:
            res["qd"] = self.daily(self.nwp, b, st, (hn, cn), self.use_nwp)
        return res


class RNHHourly(nn.Module):
    def __init__(self, n_dyn: int, n_static: int, n_huc: int, nwp_fields: list[int], *, hidden: int = 128,
                 nwp_d: int = 32, head: str = "cmal", cmal_k: int = 3, dropout: float = 0.2):
        super().__init__()
        self.hind = _Hindcast(n_dyn, n_static, n_huc, 0, hidden, 0, use_hourly=False)
        self.handoff = nn.Linear(2 * hidden, 2 * hidden)     # stamped RNH form: Linear([h_T ‖ c_T]) (review F3)
        self.nwp = MaskedMeanNWP(nwp_fields, nwp_d)
        self.dec = nn.LSTM(nwp_d + N_FC_CH + 32, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head_kind = head
        self.head = CMALHead(hidden, 1, cmal_k) if head == "cmal" else MonotoneQuantileHead(hidden, 1)

    def forward(self, b: dict) -> dict:
        h, c, st = self.hind(b, return_cell=True)
        h0, c0 = self.handoff(torch.cat([h, c], -1)).chunk(2, -1)
        state = (torch.tanh(h0)[None].contiguous(), c0[None].contiguous())
        out, _ = self.dec(_forecast_inputs(self.nwp, b, st, True), state)
        return {"qh_par" if self.head_kind == "cmal" else "qh": self.head(self.drop(out[:, LEAD_STEPS]))}


class LSTMHourly(nn.Module):
    """§4.2, with the §2.8 information set (review F4): each hindcast hour also carries its day's daily inputs
    (``x_dyn`` rows d − 13 … d, every channel, gridMET lag-1 included); forecast hours carry zeros there, as they do
    in the observed WQ slots. The 365-day daily history before those 14 days is not in this single hourly sequence."""

    def __init__(self, n_dyn: int, n_static: int, n_huc: int, n_hourly: int, nwp_fields: list[int], *,
                 hidden: int = 128, nwp_d: int = 32, dropout: float = 0.2):
        super().__init__()
        self.static = StaticNet(n_static, n_huc)
        self.nwp = MaskedMeanNWP(nwp_fields, nwp_d)
        self.n_dyn = n_dyn
        self.n_in = n_hourly + n_dyn + nwp_d + N_FC_CH + 1 + 32
        self.lstm = nn.LSTM(self.n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = MonotoneQuantileHead(hidden, 1)
        self.n_hourly = n_hourly

    def forward(self, b: dict) -> dict:
        st = self.static(b["x_static"], b["huc"])
        xh = torch.nan_to_num(b["x_hourly"], nan=0.0)                          # (B, 336, n_hourly)
        B, Hh, _ = xh.shape
        days = torch.repeat_interleave(b["x_dyn"][:, -(Hh // 24):].to(xh.dtype), 24, dim=1)   # (B, 336, n_dyn)
        fc_part = _forecast_inputs(self.nwp, b, st, True)[..., :-32]           # (B, 72, nwp_d + N_FC_CH)
        hind = torch.cat([xh, days, torch.zeros(B, Hh, fc_part.shape[-1], device=xh.device, dtype=xh.dtype),
                          torch.zeros(B, Hh, 1, device=xh.device, dtype=xh.dtype)], -1)
        fore = torch.cat([torch.zeros(B, H_FC, self.n_hourly + self.n_dyn, device=xh.device, dtype=xh.dtype),
                          fc_part.to(xh.dtype), torch.ones(B, H_FC, 1, device=xh.device, dtype=xh.dtype)], -1)
        seq = torch.cat([hind, fore], 1)
        seq = torch.cat([seq, st[:, None].expand(-1, seq.shape[1], -1).to(seq.dtype)], -1)
        out, _ = self.lstm(seq)
        return {"qh": self.head(self.drop(out[:, Hh + torch.tensor(LEAD_STEPS, device=out.device)]))}
