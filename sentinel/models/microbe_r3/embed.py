# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The frozen, label-free window embedding φ of R3-A (round-3 amendment §3.2).

**What φ is.**
- The 5-mer count profile of the 150-bp harmonised window (1,024-d), L1-normalised (``dna.kmer_profile``).
- It is projected to 64 dimensions by a PCA, fitted **once** on the union of two window sets:
  - the NEON-development windows;
  - the EMP-freshwater windows of the 2,969 samples kept by the cycle-6 exclusion (``microbe_emp_exclusion.json``;
    the kept ids are checked against its ``included_ids_sha256``).
- **No England sequence enters the fit.**

**How it is computed.** The PCA is the eigen-decomposition of the covariance of the distinct windows, each window
once (unweighted). It is deterministic: the components are ordered by decreasing eigenvalue, and each component's
sign makes its largest-magnitude loading positive.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths

K = 5
DIM = 64
L = 150


def profiles(windows) -> np.ndarray:
    from sentinel.models.microbe.dna import kmer_profile

    return kmer_profile(list(windows), k=K)


def emp_windows(exclusion_file: Path | None = None) -> pd.Series:
    """Reads per 150-bp window over the EMP-freshwater samples kept by the cycle-6 exclusion (sha-checked)."""
    ex = json.loads(Path(exclusion_file or paths.REPO_ROOT / "docs" / "preregistration"
                         / "microbe_emp_exclusion.json").read_text())
    e = paths.PROCESSED / "emp_freshwater"
    smp = pd.read_parquet(e / "samples.parquet")
    excluded = {str(r["sample_id"]) for r in ex["excluded"]}
    keep = sorted(s for s in smp["sample_id"].astype(str) if s not in excluded)
    if hashlib.sha256("\n".join(keep).encode()).hexdigest() != ex["included_ids_sha256"]:
        raise ValueError("the EMP samples kept here differ from the cycle-6 exclusion record")
    tok = pd.read_parquet(e / "tokens.parquet")
    tok = tok[tok["sample_id"].astype(str).isin(set(keep))]
    seq = pd.read_parquet(e / "sequences.parquet").set_index("seq_id")["sequence"].str[:L]
    w = tok["seq_id"].map(seq)
    ok = w.notna() & (w.str.len() == L)
    return tok.loc[ok, "count"].astype(float).groupby(w[ok].to_numpy()).sum()


def fit_pca(windows, dim: int = DIM) -> dict:
    """{"mean": [1024], "components": [dim x 1024], "eigenvalues": [dim], "n_windows": n} from distinct windows."""
    X = profiles(sorted(set(windows))).astype(np.float64)
    mu = X.mean(0)
    Xc = X - mu
    C = (Xc.T @ Xc) / max(len(X) - 1, 1)
    val, vec = np.linalg.eigh(C)
    order = np.argsort(val)[::-1][:dim]
    comp = vec[:, order].T
    sign = np.sign(comp[np.arange(dim), np.abs(comp).argmax(1)])
    comp = comp * sign[:, None]
    return {"mean": mu.astype(np.float32), "components": comp.astype(np.float32),
            "eigenvalues": val[order].astype(np.float32), "n_windows": int(len(X))}


def embed(windows, pca: dict) -> np.ndarray:
    """φ of each window: [n x dim] float32."""
    X = profiles(windows)
    return ((X - pca["mean"]) @ pca["components"].T).astype(np.float32)
