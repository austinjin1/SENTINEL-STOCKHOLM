# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SatWQ-Atlas (orbit_round3_amendment.md §2.3; cap: 1 selectable configuration + 4 non-selectable ablations).

1. **Band token** = val_embed(asinh(ρ / 0.01)) + wl_embed(sinusoidal(λ)) + E_proc[processor]. This is the v1 token
   plus a learned processor embedding: 0 = Sen2Cor L2A (view S), 1 = ACOLITE (view A and history members).
   - λ is the band's SRF centroid (:mod:`.srf`). ρ of view A is the AquaCorr value as stored, which is on the
     reflectance scale (``atlas_data`` docstring: the amendment's "π·Rrs" assumed Rrs columns).
   - Ablation (A-b) replaces the λ term with a per-(sensor, band) embedding.
2. **Acquisition encoder:** v1's spectral Transformer and v1's pixel pooling. The layer names are v1's, so the
   SSL-initialised v1 weights transfer by name (:meth:`load_v1_encoder`). Every view and sensor shares it.
   - **View S:** the S2 water-pixel set of v1 (≤ 64 pixels), with pixel offsets.
   - **View A:** the AquaCorr window statistics as one pseudo-pixel at offset 0. Tokens are the per-band medians;
     MLP(asinh(π·std / 0.01), cv) is added to each token; MLP(log1p(window_valid_pixels)) is added to the pooled
     embedding.
   - The target embedding is the mean of the embeddings of the views present. View dropout (training only) is
     p = 0.3 for each view, never both; it is drawn in :class:`AtlasSet`.
3. **Lake history H:** each member is a view-A embedding plus MLP(cos SZA, cos VZA, cos RAA, sensor one-hot, Δt in
   years, DOY sin / cos). Members pass through 2 SAB blocks (4 heads), then PMA with 1 seed, giving ℓ. An empty set
   uses a learned token; the whole set is dropped with p = 0.3 in training. No count feature.
4. **Fusion:** LayerNorm → MLP([target, ℓ, target − Wℓ, geometry, DOY]) → h (d = 64). Geometry is cos SZA,
   cos VZA, cos RAA and sensor one-hot. No latitude or longitude anywhere.
5. **Heads:** one K = 5 Gaussian mixture per target in standardised log10.

New layers whose output is added to a v1 quantity start at zero: E_proc, the side MLP and the window MLP. At the
first step, view S therefore computes exactly v1's chip embedding from the transferred weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..orbit.satwq import REFL_SCALE, sinusoidal

SENSORS = ("S2A", "S2B", "L5", "L7", "L8", "L9")
N_GEO = 3 + len(SENSORS)                # cos SZA, cos VZA, cos RAA, sensor one-hot
N_META = 3 + len(SENSORS) + 1 + 2       # + Δt (years) + DOY sin / cos
N_SIDE = 2                              # asinh(π·std / 0.01), cv
PROC_S, PROC_A = 0, 1
TRANSFER = ("val_embed", "wl_embed", "cls", "spec", "pix_pos", "pool_q", "pool", "pool_proj")
BAND_MODES = ("lambda", "onehot")


def _mlp(n_in: int, d: int, zero_out: bool = False) -> nn.Sequential:
    m = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
    if zero_out:
        nn.init.zeros_(m[2].weight)
        nn.init.zeros_(m[2].bias)
    return m


class SatWQAtlas(nn.Module):
    def __init__(self, n_targets: int, *, d: int = 64, n_layers: int = 3, n_heads: int = 4, k: int = 5,
                 dropout: float = 0.1, n_sab: int = 2, band_mode: str = "lambda", n_band_ids: int = 0,
                 use_history: bool = True):
        super().__init__()
        if band_mode not in BAND_MODES:
            raise ValueError(f"band_mode {band_mode!r}: one of {BAND_MODES}")
        self.d, self.k, self.nt, self.band_mode, self.use_history = d, k, n_targets, band_mode, use_history
        # --- v1 acquisition encoder (names as SatWQNet: weights transfer by name)
        self.val_embed = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.wl_embed = nn.Linear(32, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, n_heads, 2 * d, dropout, batch_first=True, norm_first=True,
                                         activation="gelu")
        self.spec = nn.TransformerEncoder(enc, n_layers, enable_nested_tensor=False)
        self.pix_pos = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.pool_proj = nn.Linear(2 * d, d)
        # --- new: processor embedding, view-A side inputs, band one-hot (ablation A-b)
        self.proc = nn.Embedding(2, d)
        nn.init.zeros_(self.proc.weight)
        self.side = _mlp(N_SIDE, d, zero_out=True)
        self.wvp = _mlp(1, d, zero_out=True)
        if band_mode == "onehot":
            if n_band_ids <= 0:
                raise ValueError("band_mode 'onehot' needs n_band_ids")
            self.band_emb = nn.Embedding(n_band_ids, d)
        self.view_empty = nn.Parameter(torch.zeros(d))
        # --- lake history
        if use_history:
            self.meta = _mlp(N_META, d)
            self.sab = nn.ModuleList([nn.TransformerEncoderLayer(d, n_heads, 2 * d, dropout, batch_first=True,
                                                                 norm_first=True, activation="gelu")
                                      for _ in range(n_sab)])
            self.pma_seed = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.pma = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
            self.pma_norm = nn.LayerNorm(d)
            self.pma_ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.lake_proj = nn.Linear(d, d, bias=False)
        self.set_empty = nn.Parameter(torch.zeros(d))
        # --- fusion and heads
        self.geo = _mlp(N_GEO, d)
        self.doy = _mlp(2, d)
        n_in = 5 * d
        self.fuse = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * d, d), nn.GELU())
        self.head = nn.Linear(d, n_targets * 3 * k)

    # ----------------------------------------------------------------------------------------------- encoder
    def encode_tokens(self, refl, lam, band_mask, proc: int, bid=None, side=None):
        """refl / lam / band_mask [N, B] (+ bid [N, B] long, side [N, B, 2]) -> per-pixel embeddings [N, d]."""
        v = torch.asinh(torch.nan_to_num(refl, 0.0) / REFL_SCALE)[..., None]
        if self.band_mode == "lambda":
            pos = self.wl_embed(sinusoidal(lam))
        else:
            pos = self.band_emb(bid.clamp(min=0))
        tok = self.val_embed(v) + pos + self.proc.weight[proc]
        if side is not None:
            tok = tok + self.side(torch.nan_to_num(side, 0.0))
        tok = torch.cat([self.cls.expand(tok.shape[0], -1, -1).to(tok.dtype), tok], 1)
        none = ~band_mask.any(1)
        pad = torch.cat([torch.zeros_like(band_mask[:, :1]), ~band_mask], 1)
        h = self.spec(tok, src_key_padding_mask=pad)[:, 0]
        return torch.where(none[:, None], torch.zeros_like(h), h)

    def pool_pixels(self, emb, pix_mask, offsets):
        """emb [C, P, d]; pix_mask [C, P]; offsets [C, P, 2] -> [C, d] (v1's attention + mean pooling)."""
        C = emb.shape[0]
        r = torch.sqrt((offsets ** 2).sum(-1, keepdim=True))
        emb = emb + self.pix_pos(torch.cat([offsets, r], -1) / 7.0).to(emb.dtype)
        q = self.pool_q.expand(C, -1, -1).to(emb.dtype)
        att, _ = self.pool(q, emb, emb, key_padding_mask=~pix_mask)
        m = pix_mask.to(emb.dtype)[..., None]
        mean = (emb * m).sum(1) / m.sum(1).clamp(min=1)
        return self.pool_proj(torch.cat([att[:, 0], mean], -1))

    def embed_view_s(self, refl, lam, band_mask, pix_mask, offsets, bid=None):
        """refl [N, P, B]; lam [N, B]; band_mask [N, P, B]; pix_mask [N, P]; offsets [N, P, 2] -> [N, d]."""
        N, P, B = refl.shape
        flat = pix_mask.reshape(-1)
        lam_p = lam[:, None, :].expand(N, P, B).reshape(-1, B)
        bid_p = None if bid is None else bid[:, None, :].expand(N, P, B).reshape(-1, B)
        emb = torch.zeros(N * P, self.d, device=refl.device, dtype=refl.dtype)
        if bool(flat.any()):
            emb[flat] = self.encode_tokens(refl.reshape(-1, B)[flat], lam_p[flat], band_mask.reshape(-1, B)[flat],
                                           PROC_S, None if bid_p is None else bid_p[flat]).to(emb.dtype)
        return self.pool_pixels(emb.reshape(N, P, self.d), pix_mask, offsets)

    def embed_view_a(self, refl, lam, band_mask, side, wvp, bid=None):
        """One pseudo-pixel per acquisition: refl / lam / band_mask [N, B]; side [N, B, 2]; wvp [N] -> [N, d]."""
        N = refl.shape[0]
        e = self.encode_tokens(refl, lam, band_mask, PROC_A, bid, side)
        pm = torch.ones(N, 1, dtype=torch.bool, device=refl.device)
        off = torch.zeros(N, 1, 2, dtype=e.dtype, device=refl.device)
        out = self.pool_pixels(e[:, None, :], pm, off)
        return out + self.wvp(torch.log1p(torch.nan_to_num(wvp, 0.0).clamp(min=0))[:, None] / 10.0)

    # ----------------------------------------------------------------------------------------------- history
    def lake_embedding(self, C: int, m_tok, m_owner, m_slot, n_slots: int):
        if m_owner is None or m_owner.numel() == 0:
            return self.set_empty.expand(C, -1)
        x = torch.zeros(C, n_slots, self.d, device=m_tok.device, dtype=m_tok.dtype)
        mask = torch.zeros(C, n_slots, dtype=torch.bool, device=m_tok.device)
        x[m_owner, m_slot] = m_tok
        mask[m_owner, m_slot] = True
        empty = ~mask.any(1)
        pad = ~mask
        pad[empty, 0] = False                         # never an all-padded row (NaN attention); replaced below
        for blk in self.sab:
            x = blk(x, src_key_padding_mask=pad)
        s = self.pma_seed.expand(C, -1, -1).to(x.dtype)
        att, _ = self.pma(s, x, x, key_padding_mask=pad)
        z = self.pma_norm(att[:, 0] + s[:, 0])
        z = z + self.pma_ff(z)
        return torch.where(empty[:, None], self.set_empty.expand(C, -1).to(z.dtype), z)

    # ----------------------------------------------------------------------------------------------- forward
    def forward(self, geo, doy, s_rows=None, s_refl=None, s_lam=None, s_band_mask=None, s_pix_mask=None,
                s_offsets=None, s_bid=None, a_rows=None, a_refl=None, a_lam=None, a_mask=None, a_side=None,
                a_wvp=None, a_bid=None, m_refl=None, m_lam=None, m_mask=None, m_side=None, m_wvp=None, m_bid=None,
                m_meta=None, m_owner=None, m_slot=None, n_slots: int = 32):
        """geo [C, N_GEO]; doy [C, 2]. View S rows ``s_rows`` [Cs] (positions in the batch) and view A rows
        ``a_rows`` [Ca]; history members flattened (``m_owner`` = batch row, ``m_slot`` = slot). Returns
        (logw, mu, sigma), each [C, T, K] (standardised)."""
        C = geo.shape[0]
        acc = torch.zeros(C, self.d, device=geo.device, dtype=geo.dtype)
        cnt = torch.zeros(C, 1, device=geo.device, dtype=geo.dtype)
        if s_rows is not None and s_rows.numel():
            es = self.embed_view_s(s_refl, s_lam, s_band_mask, s_pix_mask, s_offsets, s_bid)
            acc = acc.index_add(0, s_rows, es.to(acc.dtype))
            cnt = cnt.index_add(0, s_rows, torch.ones(len(s_rows), 1, device=geo.device, dtype=geo.dtype))
        if a_rows is not None and a_rows.numel():
            ea = self.embed_view_a(a_refl, a_lam, a_mask, a_side, a_wvp, a_bid)
            acc = acc.index_add(0, a_rows, ea.to(acc.dtype))
            cnt = cnt.index_add(0, a_rows, torch.ones(len(a_rows), 1, device=geo.device, dtype=geo.dtype))
        target = torch.where(cnt > 0, acc / cnt.clamp(min=1), self.view_empty.expand(C, -1).to(acc.dtype))
        if self.use_history and m_owner is not None and m_owner.numel():
            em = self.embed_view_a(m_refl, m_lam, m_mask, m_side, m_wvp, m_bid) + self.meta(m_meta)
            lake = self.lake_embedding(C, em, m_owner, m_slot, n_slots)
        else:
            lake = self.set_empty.expand(C, -1).to(target.dtype)
        proj = self.lake_proj(lake) if self.use_history else torch.zeros_like(lake)
        parts = [target, lake.to(target.dtype), target - proj.to(target.dtype), self.geo(geo), self.doy(doy)]
        h = self.fuse(torch.cat(parts, -1))
        o = self.head(h).reshape(C, self.nt, 3, self.k)
        return torch.log_softmax(o[:, :, 0], -1), o[:, :, 1], F.softplus(o[:, :, 2]) + 1e-3

    @torch.no_grad()
    def load_v1_encoder(self, v1_state: dict) -> list[str]:
        """Copy v1's (SSL-initialised) spectral encoder and pixel pooling by name. Returns the names copied."""
        own = self.state_dict()
        done = []
        for name, v in v1_state.items():
            if name.split(".")[0] not in TRANSFER or name not in own:
                continue
            if own[name].shape != v.shape:
                raise ValueError(f"shape mismatch for {name}: {tuple(own[name].shape)} vs {tuple(v.shape)}")
            own[name] = v.clone()
            done.append(name)
        self.load_state_dict(own)
        return done
