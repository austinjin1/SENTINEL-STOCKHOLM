#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R4-A prep: the per-sample 150-bp window sets and their frozen phi, for M3 round-4 DEVELOPMENT.

Label-free except that it loads the development design to know which samples exist; no target
value is read, written or used here.

**Rows.** ``design.load_design(with_release_v1=True)`` -- development events plus the
DP1.20141.001 release events that the cross-release schemes test on. ``allow_holdout`` is never
passed, so the holdout labels and the pre-2017 reserve are not on disk for this process.

**phi.** Exactly R3-A's frozen embedding (round-3 amendment §3.2), reused, not refitted: the
PCA in ``sentinel_runs/microbe/r3a/prep/v2/pca.npz``, whose sha256 is checked against that
directory's registered record. A window outside the R3-A vocabulary gets its phi from the same
frozen PCA -- the projection is a fixed linear map, so this adds no fitting of any kind.

**Clusters** (for the vocabulary dropout of ``viae.vocab_dropout``) come from R3-A prep v2 where
the window is in its vocabulary; a window outside it is its own cluster. No clustering is fitted
here.

Outputs, under ``/shared/data03/bcheng/microbe_r4/prep/`` (0444 once written):
  ``windows.npz``   phi [W,64] float32, cluster [W] int32, in_r3a [W] bool
  ``sets.npz``      CSR of sample x window read counts: indptr/indices/data, plus sample_id order
  ``meta.json``     counts and the sha256 of each output

    PYTHONPATH=. python -B scripts/train/round4/r4a_prep.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]   # scripts/train/round4/<file> -> repo root
sys.path.insert(0, str(REPO))

OUT = Path("/shared/data03/bcheng/microbe_r4/prep")
R3A_PREP = Path("/home/bcheng/STOCKHOLM/sentinel_runs/microbe/r3a/prep/v2")
L = 150


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    from sentinel.models.microbe import design, dna
    from sentinel.models.microbe_r3 import embed

    # --- the frozen R3-A PCA, checked against its registered record -------------------------
    rec = json.loads((R3A_PREP / "prep_record.json").read_text())
    for name in ("pca.npz", "windows150.parquet"):
        got = sha(R3A_PREP / name)
        if got != rec["sha256"][name]:
            raise SystemExit(f"R3-A prep v2 {name} sha256 {got} != recorded {rec['sha256'][name]}")
    pca = np.load(R3A_PREP / "pca.npz")
    r3a_win = pd.read_parquet(R3A_PREP / "windows150.parquet")
    r3a_cluster = dict(zip(r3a_win["w150"].to_numpy(), r3a_win["cluster"].to_numpy()))
    print(f"[prep] R3-A PCA ok; {len(r3a_cluster)} windows in its vocabulary", flush=True)

    # --- development rows (+ the .001 release events the cross-release schemes test on) ------
    d = design.load_design(with_release_v1=True)
    if d.includes_holdout:
        raise SystemExit("refusing: the design includes holdout rows")
    print(f"[prep] samples={len(d.samples)} tokens={len(d.tokens)} seqs={len(d.sequences)}", flush=True)

    # --- per-token 150-bp window ------------------------------------------------------------
    prim = d.samples["primer_set"].astype(str).reindex(d.tokens["sample_id"]).to_numpy()
    sp = pd.DataFrame({"seq_id": d.tokens["seq_id"].to_numpy(), "primer": prim}).drop_duplicates("seq_id")
    seq = (d.sequences.drop_duplicates("seq_id").set_index("seq_id")["sequence"]
           .reindex(sp["seq_id"]).to_numpy())
    win = [dna.v4_window(s_, p_, L) for s_, p_ in zip(seq, sp["primer"].to_numpy())]
    wmap = pd.Series(win, index=sp["seq_id"].to_numpy())
    tok = d.tokens.assign(w150=d.tokens["seq_id"].map(wmap).to_numpy())
    keep = tok["w150"].notna()
    dropped = int((~keep).sum())
    tok = tok[keep]
    print(f"[prep] tokens with a harmonised window: {len(tok)} (dropped {dropped}, "
          f"{dropped / (len(tok) + dropped):.3f} of tokens)", flush=True)

    # --- vocabulary and phi ------------------------------------------------------------------
    windows = np.array(sorted(set(tok["w150"].to_numpy())))
    W = len(windows)
    in_r3a = np.array([w in r3a_cluster for w in windows])
    print(f"[prep] distinct windows={W}; in the R3-A vocabulary: {int(in_r3a.sum())} "
          f"({in_r3a.mean():.3f})", flush=True)
    phi = np.empty((W, pca["components"].shape[0]), dtype=np.float32)
    CH = 20000
    for i in range(0, W, CH):
        X = embed.profiles(windows[i:i + CH]).astype(np.float64)
        phi[i:i + CH] = ((X - pca["mean"]) @ pca["components"].T).astype(np.float32)
        print(f"[prep]   phi {min(i + CH, W)}/{W}", flush=True)
    nxt = int(max(r3a_cluster.values())) + 1 if r3a_cluster else 0
    cluster = np.empty(W, dtype=np.int32)
    for j, w in enumerate(windows):
        if w in r3a_cluster:
            cluster[j] = r3a_cluster[w]
        else:
            cluster[j] = nxt
            nxt += 1

    # --- the sample x window count matrix (CSR) ----------------------------------------------
    sample_ids = np.array(sorted(set(tok["sample_id"].astype(str).to_numpy())))
    si = pd.Series(np.arange(len(sample_ids)), index=sample_ids)
    wi = pd.Series(np.arange(W), index=windows)
    rows = si.reindex(tok["sample_id"].astype(str).to_numpy()).to_numpy()
    cols = wi.reindex(tok["w150"].to_numpy()).to_numpy()
    vals = tok["count"].astype(np.float32).to_numpy()
    agg = pd.DataFrame({"r": rows, "c": cols, "v": vals}).groupby(["r", "c"], sort=True)["v"].sum()
    rr = agg.index.get_level_values(0).to_numpy()
    cc = agg.index.get_level_values(1).to_numpy().astype(np.int32)
    vv = agg.to_numpy().astype(np.float32)
    indptr = np.zeros(len(sample_ids) + 1, dtype=np.int64)
    np.add.at(indptr, rr + 1, 1)
    indptr = np.cumsum(indptr)
    per = np.diff(indptr)
    print(f"[prep] nnz={len(vv)}; windows per sample: min={per.min()} median={int(np.median(per))} "
          f"max={per.max()}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "windows.npz", phi=phi, cluster=cluster, in_r3a=in_r3a)
    np.savez(OUT / "sets.npz", indptr=indptr, indices=cc, data=vv, sample_id=sample_ids)
    meta = {
        "created": pd.Timestamp.utcnow().isoformat(),
        "r3a_prep_record_sha256": sha(R3A_PREP / "prep_record.json"),
        "n_samples": int(len(sample_ids)), "n_windows": int(W), "nnz": int(len(vv)),
        "n_windows_in_r3a_vocab": int(in_r3a.sum()),
        "tokens_kept": int(len(tok)), "tokens_dropped_no_window": dropped,
        "windows_per_sample": {"min": int(per.min()), "median": int(np.median(per)),
                               "max": int(per.max())},
        "sha256": {n: sha(OUT / n) for n in ("windows.npz", "sets.npz")},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    for n in ("windows.npz", "sets.npz", "meta.json"):
        os.chmod(OUT / n, 0o444)
    print(json.dumps(meta, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
