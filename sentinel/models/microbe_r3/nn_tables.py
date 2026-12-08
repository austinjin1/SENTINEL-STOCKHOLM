# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The -nn comparators of R3-A (round-3 amendment §3.7): V4-XGB-nn, V4-Ridge-nn and their matched ensemble.

**The reassignment.** Each England window that is not in the NEON development vocabulary is reassigned, label-free,
to its nearest NEON development window by ungapped Hamming distance. Ties go to the more abundant window
(``hamming.nearest``). The frozen England-form tables are then applied unchanged.
- The reassignment is at the units of those tables: the harmonised 230-bp window, the ``v4`` unit key.
- A reassigned window takes the NEON window's sequence, so its unit key, genus, family and order are those of the
  NEON window.
- A window already in the vocabulary is left as it is.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def reassign(ea_design, neon_windows, neon_abundance, neon_tax: pd.DataFrame) -> tuple[object, dict]:
    """(a copy of the England design with every OOV window replaced by its nearest NEON window, report).
    ``neon_tax``: the exact-window NEON taxonomy (index window; genus, family, order), re-applied after the
    reassignment."""
    from sentinel.models.microbe.design import Design
    from sentinel.models.microbe_r3 import hamming as H

    neon_windows = list(neon_windows)
    vocab = set(neon_windows)
    seq = ea_design.sequences.set_index("seq_id")["sequence"]
    oov_ids = [s for s, w in seq.items() if w not in vocab]
    best, dist = H.nearest([seq[s] for s in oov_ids], neon_windows, np.asarray(neon_abundance, float))
    new_seq = seq.copy()
    for s, b in zip(oov_ids, best):
        if b >= 0:
            new_seq[s] = neon_windows[b]
    # a reassigned window keeps its seq_id (tokens unchanged); its sequence is now the NEON window
    Q = pd.DataFrame({"seq_id": new_seq.index, "sequence": new_seq.to_numpy(),
                      "length": new_seq.str.len().to_numpy()})
    tok = ea_design.tokens.copy()
    win = tok["seq_id"].map(new_seq)
    for col in ("genus", "family", "order"):
        tok[col] = win.map(neon_tax[col]).to_numpy() if col in neon_tax else None
    rep = {"n_windows": int(len(seq)), "n_oov": int(len(oov_ids)),
           "distance_quartiles": [float(x) for x in np.quantile(dist[dist >= 0], [0.25, 0.5, 0.75])]
           if (dist >= 0).any() else [],
           "map_sha256": hashlib.sha256("\n".join(f"{s}\t{new_seq[s]}" for s in oov_ids).encode()).hexdigest()}
    return Design(ea_design.samples, tok, Q, ea_design.holdout_rule, False), rep


def reassign_tokens(design, train_ids, test_ids) -> tuple[object, dict]:
    """Token-level reassignment for a design of full ASV sequences with mixed primers (NEON; DG-A).

    - Each test token whose 230-bp window is not among the training windows takes the seq_id of a training
      sequence carrying its nearest training window: the most reads, then the smaller seq_id.
    - Training tokens come first, so a unit's window is read with the primer of a training sample, as
      ``dna.add_v4_units`` does.
    - A test token without a window is left as it is."""
    from sentinel.models.microbe.design import Design
    from sentinel.models.microbe_ea.rdp import seq_windows
    from sentinel.models.microbe_r3 import hamming as H

    tok = design.tokens
    trs, tes = set(map(str, train_ids)), set(map(str, test_ids))
    tr_tok, te_tok = tok[tok["sample_id"].isin(trs)], tok[tok["sample_id"].isin(tes)]
    w = seq_windows(Design(design.samples, pd.concat([tr_tok, te_tok]), design.sequences, design.holdout_rule,
                           design.includes_holdout))
    trw = tr_tok.assign(win=tr_tok["seq_id"].map(w))
    trw = trw[trw["win"].notna()]
    ab_seq = trw.groupby(["win", "seq_id"])["count"].sum().reset_index().sort_values(
        ["win", "count", "seq_id"], ascending=[True, False, True])
    rep = ab_seq.drop_duplicates("win").set_index("win")["seq_id"]
    ab_win = trw.groupby("win")["count"].sum()
    tew = te_tok["seq_id"].map(w)
    oov = sorted({x for x in tew.dropna().unique() if x not in rep.index})
    best, dist = H.nearest(oov, list(ab_win.index), ab_win.to_numpy())
    to_rep = {o: rep[ab_win.index[b]] for o, b in zip(oov, best) if b >= 0}
    new_te = te_tok.assign(seq_id=[to_rep.get(x, s) if isinstance(x, str) else s for x, s in zip(tew, te_tok["seq_id"])])
    rest = tok[~tok["sample_id"].isin(trs | tes)]
    out = Design(design.samples, pd.concat([tr_tok, new_te, rest], ignore_index=True), design.sequences,
                 design.holdout_rule, design.includes_holdout)
    return out, {"n_oov_windows": len(oov), "n_reassigned": len(to_rep),
                 "median_distance": float(np.median(dist[dist >= 0])) if (dist >= 0).any() else None}
