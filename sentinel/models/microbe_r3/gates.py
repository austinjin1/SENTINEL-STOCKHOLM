# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Label-free gates G-A1 and G-A2 of R3-A (round-3 amendment §3.4). Computed once, after the England read stream and
before the ids freeze, from windows only.

- **G-A1.** The median per-sample OOV read share is **≥ 0.25**. A read is OOV when its 150-bp window is not in the
  NEON development vocabulary.
- **G-A2.** At least **0.30** of the pooled OOV read mass lies in windows more than 3 mismatches (ungapped Hamming)
  from every NEON development window.

The 150-bp view of a harmonised 230-bp window is its first 150 bases. The 230-bp window starts right after the 515F
3′ core in both networks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.models.microbe_r3 import hamming as H

L150 = 150
G_A1 = 0.25
G_A2 = 0.30


def view150(design) -> pd.DataFrame:
    """Tokens with their 150-bp window (column ``w150``); a token without a window is dropped."""
    from sentinel.models.microbe.dna import v4_window

    tok, S = design.tokens, design.samples
    prim = S["primer_set"].astype(str).reindex(tok["sample_id"]).to_numpy()
    sp = pd.DataFrame({"seq_id": tok["seq_id"].to_numpy(), "primer": prim}).drop_duplicates("seq_id")
    seq = design.sequences.drop_duplicates("seq_id").set_index("seq_id")["sequence"].reindex(sp["seq_id"]).to_numpy()
    w = pd.Series([v4_window(s_, p_, L150) for s_, p_ in zip(seq, sp["primer"].to_numpy())],
                  index=sp["seq_id"].to_numpy(), dtype=object)
    out = tok.assign(w150=tok["seq_id"].map(w).to_numpy())
    return out[out["w150"].notna()]


def neon_vocabulary(design, ids) -> pd.Series:
    """Reads per 150-bp window over the NEON development samples ``ids``."""
    t = view150(design)
    t = t[t["sample_id"].isin(set(map(str, ids)))]
    return t["count"].astype(float).groupby(t["w150"].to_numpy()).sum()


def gate_values(ea_design, neon_vocab: pd.Series) -> dict:
    t = view150(ea_design)
    c = t["count"].astype(float)
    oov = ~t["w150"].isin(set(neon_vocab.index))
    share = (c * oov).groupby(t["sample_id"]).sum() / c.groupby(t["sample_id"]).sum()
    mass = c[oov.to_numpy()].groupby(t.loc[oov.to_numpy(), "w150"].to_numpy()).sum()
    far = H.far_share(list(mass.index), mass.to_numpy(), list(neon_vocab.index), min_mismatch=4) if len(mass) else 0.0
    med = float(share.median())
    return {"oov_share_median": med, "oov_far_share": far, "g_a1_pass": bool(med >= G_A1),
            "g_a2_pass": bool(far >= G_A2), "n_samples": int(share.size), "n_oov_windows": int(len(mass)),
            "n_neon_windows": int(len(neon_vocab)), "oov_share_quartiles": [float(x) for x in
                                                                          share.quantile([0.25, 0.5, 0.75])]}
