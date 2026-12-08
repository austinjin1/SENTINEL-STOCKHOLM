# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Label-free England design for the transfer look ``M3E/test`` (M3E protocol §2.3, §3; deviations 02 §4.3).

**Inputs.** The read stream's outputs, ``processed/ea_biofilm/{samples,tokens,sequences}.parquet``. Every England
sequence is the 230-bp window that follows the 515F core in R1, and its ``seq_id`` is the sha1 of that window. No
chemistry file is touched here.

**What it builds.** A ``Design`` that the NEON models read exactly as they read a NEON design:
- **Units.** The window is placed where ``dna.v4_window`` finds it for a ``V4V5`` read (the read start). The V4 unit
  key is therefore the NEON key "v4:" + sha1(window)[:16] for the same window.
- **Taxonomy** (M3E §3). Genus, family and order of an England window come from an **exact match** to the V4 windows
  of the NEON sequences, by read-weighted majority. An unmatched window is unassigned. The classifier-genus version
  (round-3 amendment §4.3) is a separate comparator and does not change this design.
- **Samples.** ``sample_id`` = ENA run; ``group`` = the letter group (the first character of the title; the cluster
  unit); ``collect_date`` from ENA; ``primer_set`` = "V4V5"; ``source_product`` = "EA_PRJEB90117". There are no
  coordinates or elevation (M3E §3); descriptors are off for every model.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.models.microbe import dna
from sentinel.models.microbe.design import Design

RANKS = ("genus", "family", "order")
SOURCE = "EA_PRJEB90117"


def neon_window_taxonomy(tokens: pd.DataFrame, sequences: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """{window: genus, family, order} from NEON sequences by read-weighted majority per rank (ties: label order).

    Lead ruling EA-2 (England review E9). "Unassigned" counts as a category in the vote, as in ``niche._majority``.
    A window whose NEON reads are mostly unassigned at a rank stays unassigned (None) at that rank, rather than
    taking a genus that only a minority of its reads carried."""
    prim = samples.set_index("sample_id")["primer_set"] if "sample_id" in samples else samples["primer_set"]
    seq = sequences.set_index("seq_id")["sequence"]
    t = tokens.copy()
    t["primer"] = t["sample_id"].map(prim)
    t["sequence"] = t["seq_id"].map(seq)
    t["window"] = [dna.v4_window(s, p) for s, p in zip(t["sequence"], t["primer"])]
    t = t[t["window"].notna()]
    out = {}
    UN = "__unassigned__"
    for r in RANKS:
        lab = t[r].where(t[r].notna() & (t[r].astype(str) != ""), UN).astype(str)
        w = t.assign(_lab=lab).groupby(["window", "_lab"])["count"].sum().reset_index()
        w = w.sort_values(["window", "count", "_lab"], ascending=[True, False, True], kind="stable")
        win = w.drop_duplicates("window").set_index("window")["_lab"]
        out[r] = win.where(win != UN, None)
    return pd.DataFrame(out)


def build(ea_dir: Path, neon_tax: pd.DataFrame) -> Design:
    """The England design from the stream outputs in ``ea_dir`` (label-free)."""
    ea_dir = Path(ea_dir)
    smp = pd.read_parquet(ea_dir / "samples.parquet")
    tok = pd.read_parquet(ea_dir / "tokens.parquet")
    seq = pd.read_parquet(ea_dir / "sequences.parquet")
    bad = [s for s, w in zip(seq["seq_id"], seq["sequence"]) if hashlib.sha1(str(w).encode()).hexdigest() != s]
    if bad:
        raise ValueError(f"{len(bad)} England windows do not hash to their seq_id, e.g. {bad[0]}")
    win = seq.set_index("seq_id")["sequence"]
    t = tok.copy()
    t["window"] = t["seq_id"].map(win)
    for r in RANKS:
        t[r] = t["window"].map(neon_tax[r]) if r in neon_tax else None
    t = t.drop(columns=["window"])
    S = pd.DataFrame({
        "sample_id": smp["sample_id"].astype(str).to_numpy(),
        "group": smp["group"].astype(str).to_numpy(),
        "site_id": smp["sample_id"].astype(str).to_numpy(),          # England ids are anonymised per year
        "domain_id": smp["group"].astype(str).to_numpy(),
        "collect_date": pd.to_datetime(smp["collection_date"]).to_numpy(),
        "primer_set": "V4V5",
        "source_product": SOURCE,
        "n_reads": smp["n_reads"].to_numpy(),
        "n_seqs": smp["sample_id"].map(t.groupby("sample_id").size()).fillna(0).astype(int).to_numpy(),
        "aquatic_type": "stream",
        "latitude": np.nan, "longitude": np.nan, "elevation": np.nan,
    }).set_index("sample_id", drop=False)
    Q = pd.DataFrame({"seq_id": seq["seq_id"], "sequence": seq["sequence"], "length": seq["sequence"].str.len()})
    return Design(S, t, Q, {"kind": "date_from", "date": "2100-01-01"}, False)


def unit_overlap(ea: Design, neon_windows: set) -> pd.Series:
    """Per sample, the share of retained reads whose 230-bp window is NOT in the NEON development vocabulary (out of
    vocabulary). Label-free and descriptive: the per-sample OOV share of ruling EA-1, at the 230-bp unit of the
    tables. Gate G-A1 is defined at the 150-bp view and is computed by ``microbe_r3.gates`` (R3-A review F7)."""
    win = ea.sequences.set_index("seq_id")["sequence"]
    t = ea.tokens.assign(window=ea.tokens["seq_id"].map(win))
    t["oov"] = ~t["window"].isin(neon_windows)
    c = t["count"].astype(float)
    return (c * t["oov"]).groupby(t["sample_id"]).sum() / c.groupby(t["sample_id"]).sum()
