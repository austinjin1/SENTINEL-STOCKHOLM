# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Genus classifier for the classifier-genus Warren recipe (round-3 amendment §4.3): the RDP naive Bayesian
classifier of Wang et al. 2007, as DADA2's ``assignTaxonomy`` implements it, trained on SILVA 138.2 SSU Ref NR99
trimmed to the harmonised V4 window. **One classifier assigns genus to the NEON and the England windows alike.**

**Training.**
- k = 8 overlapping words, counted once per sequence.
- n(w) = number of training sequences that hold word w; N = number of training sequences.
- n(w, g) = number of sequences of genus g that hold w; M_g = number of sequences of g.
- Word prior P_w = (n(w) + 0.5) / (N + 1).
- P(w | g) = (n(w, g) + P_w) / (M_g + 1).

**Classification.**
- A query's score for genus g is Σ log P(w | g) over its distinct words; the genus is the argmax.
- Bootstrap confidence: B draws, each of len(words) // 8 words with replacement; the share of draws whose argmax is
  the full-word genus.
- A genus is assigned when the confidence is ≥ 0.90 (Warren et al.'s threshold); otherwise the window is
  unassigned.
- Declared deviation (amendment §4.3): B = 100, where Warren used 1,000, for CPU.
- Computation: log P(w | g) = log P_w − log(M_g + 1) + Δ(w, g), where Δ(w, g) = log(n(w, g) + P_w) − log P_w is zero
  whenever n(w, g) = 0. The term Σ log P_w is the same for every genus, so the argmax uses the sparse Δ only. This
  is exact; ``test_microbe_ea_rdp.py`` checks it against the dense formula.

**Reference and scope.**
- Bacteria and Archaea only (SILVA 138.2 ranks: domain; phylum; class; order; family; genus). RNA is read as DNA.
- The window is the 230 bp after the first 515F 3′ core (``dna.V4_CORE_515F``) found anywhere in the reference
  sequence.
- Training sequences whose genus is missing or a placeholder (``uncultured``, ``metagenome``, ``unidentified``,
  ``unknown``, ``incertae sedis``) are dropped and counted.
- Per dataset, the windows carrying the last 0.5 % of read mass are left unassigned and counted
  (:func:`mass_order`).
"""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
from scipy import sparse

K = 8
N_BOOT = 100
MIN_CONF = 0.90
KEEP_MASS = 0.995
PLACEHOLDER = ("uncultured", "metagenome", "unidentified", "unknown", "incertae sedis")
_CODE = np.full(256, 255, np.uint8)
for _i, _c in enumerate(b"ACGT"):
    _CODE[_c] = _i


def words(seq: str) -> np.ndarray:
    """Distinct 8-mer codes of a sequence (words with a non-ACGT base are skipped)."""
    a = _CODE[np.frombuffer(seq.upper().replace("U", "T").encode(), np.uint8)]
    if len(a) < K:
        return np.zeros(0, np.int64)
    ok = a != 255
    a = np.where(ok, a, 0).astype(np.int64)
    w = np.zeros(len(a) - K + 1, np.int64)
    good = np.ones(len(a) - K + 1, bool)
    for i in range(K):
        w = (w << 2) | a[i:len(a) - K + 1 + i]
        good &= ok[i:len(a) - K + 1 + i]
    return np.unique(w[good])


def genus_of(taxonomy: str) -> str | None:
    parts = [p.strip() for p in taxonomy.split(";") if p.strip()]
    if len(parts) < 6 or parts[0] not in ("Bacteria", "Archaea"):
        return None
    g = parts[5]
    return None if any(p in g.lower() for p in PLACEHOLDER) else g


def silva_window(seq: str, L: int = 230) -> str | None:
    """The harmonised window of a full-length reference: the ``L`` bases after the first 515F 3′ core."""
    from sentinel.models.microbe.dna import V4_CORE_515F

    m = V4_CORE_515F.search(seq)
    if m is None or len(seq) - m.end() < L:
        return None
    return seq[m.end():m.end() + L]


def read_silva_windows(path, window_fn=silva_window) -> tuple[list, list, dict]:
    """(windows, genera, counts) from the SILVA FASTA (gzip). ``window_fn(seq)`` returns the window or None."""
    wins, gens, n = [], [], {"records": 0, "no_genus": 0, "no_window": 0, "kept": 0}
    head, buf = None, []

    def flush():
        if head is None:
            return
        n["records"] += 1
        g = genus_of(head.split(" ", 1)[1] if " " in head else "")
        if g is None:
            n["no_genus"] += 1
            return
        w = window_fn("".join(buf).upper().replace("U", "T"))
        if w is None:
            n["no_window"] += 1
            return
        wins.append(w)
        gens.append(g)
        n["kept"] += 1

    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                flush()
                head, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
        flush()
    return wins, gens, n


class RDP:
    """The trained classifier: genus labels, sequences per genus, word prior and the sparse Δ matrix."""

    def __init__(self, genera, M, n_w, N, counts):
        self.genera = np.asarray(genera)
        self.M = np.asarray(M, np.float64)
        self.n_w = np.asarray(n_w, np.float64)
        self.N = int(N)
        self.counts = sparse.csr_matrix(counts)
        pw = (self.n_w + 0.5) / (self.N + 1)
        self.log_m1 = np.log(self.M + 1)
        d = self.counts.astype(np.float64).tocsr()
        rows = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
        d.data = np.log(d.data + pw[rows]) - np.log(pw[rows])
        self.delta = d

    @classmethod
    def train(cls, seqs, genera) -> "RDP":
        labels, gi = np.unique(np.asarray(genera, object).astype(str), return_inverse=True)
        rows, cols = [], []
        for s, g in zip(seqs, gi):
            w = words(s)
            rows.append(w)
            cols.append(np.full(len(w), g, np.int64))
        r, c = np.concatenate(rows), np.concatenate(cols)
        counts = sparse.csr_matrix((np.ones(len(r), np.float64), (r, c)), shape=(4 ** K, len(labels)))
        counts.sum_duplicates()
        n_w = np.bincount(r, minlength=4 ** K).astype(np.float64)
        return cls(labels, np.bincount(gi, minlength=len(labels)), n_w, len(seqs), counts)

    def classify(self, seq: str, *, n_boot: int = N_BOOT, seed: int = 0) -> tuple[str | None, float]:
        w = words(seq)
        if len(w) < K:
            return None, 0.0
        D = self.delta[w]                                             # [words x genera], sparse
        full = np.asarray(D.sum(0)).ravel() - len(w) * self.log_m1
        best = int(np.argmax(full))
        rng = np.random.default_rng(seed)
        k = max(1, len(w) // 8)
        draws = rng.integers(0, len(w), (n_boot, k))
        cnt = np.zeros((n_boot, len(w)))
        np.add.at(cnt, (np.repeat(np.arange(n_boot), k), draws.ravel()), 1.0)
        boot = np.asarray((D.T @ cnt.T).T) - k * self.log_m1[None, :]
        conf = float(np.mean(np.argmax(boot, axis=1) == best))
        return str(self.genera[best]), conf

    def assign(self, seqs, *, n_boot: int = N_BOOT, seed: int = 0, min_conf: float = MIN_CONF) -> list:
        """Genus per sequence, or None below the confidence threshold. The seed is fixed per sequence, so the result
        does not depend on the order of the sequences."""
        out = []
        for s in seqs:
            g, c = self.classify(s, n_boot=n_boot, seed=seed)
            out.append(g if g is not None and c >= min_conf else None)
        return out


# ------------------------------------------------------------------------------------------------ datasets
def seq_windows(design) -> pd.Series:
    """seq_id -> harmonised 230-bp window (None when the sequence has none), as ``niche.build_unit_table`` places
    it: the primer set of the first event holding the sequence."""
    from sentinel.models.microbe.dna import v4_window

    tok, S = design.tokens, design.samples
    prim = S["primer_set"].astype(str).reindex(tok["sample_id"]).to_numpy()
    sp = pd.DataFrame({"seq_id": tok["seq_id"].to_numpy(), "primer": prim}).drop_duplicates("seq_id")
    seq = design.sequences.drop_duplicates("seq_id").set_index("seq_id")["sequence"].reindex(sp["seq_id"]).to_numpy()
    return pd.Series([v4_window(s_, p_) for s_, p_ in zip(seq, sp["primer"].to_numpy())],
                     index=sp["seq_id"].to_numpy(), dtype=object)


def window_mass(design, ids) -> pd.Series:
    """Reads per window over the samples ``ids`` (windows only; sequences without a window are left out)."""
    w = seq_windows(design)
    t = design.tokens[design.tokens["sample_id"].isin(set(map(str, ids)))]
    win = t["seq_id"].map(w)
    ok = win.notna()
    return t.loc[ok, "count"].astype(float).groupby(win[ok].to_numpy()).sum()


def mass_order(mass: pd.Series, keep: float = KEEP_MASS) -> tuple[list, dict]:
    """Windows to classify: by read mass, descending (ties by window), while the mass before the window is below
    ``keep`` of the total. The rest carry the last ``1 - keep`` of read mass and stay unassigned."""
    m = mass[mass > 0]
    df = pd.DataFrame({"w": m.index.astype(str), "m": m.to_numpy(float)}).sort_values(["m", "w"],
                                                                                      ascending=[False, True])
    tot = float(df["m"].sum())
    before = (df["m"].cumsum() - df["m"]) / tot if tot > 0 else df["m"] * 0
    sel = df[before.to_numpy() < keep]
    rep = {"n_windows": int(len(df)), "n_classified": int(len(sel)), "n_left_unassigned": int(len(df) - len(sel)),
           "mass_total": tot, "mass_classified_share": float(sel["m"].sum() / tot) if tot > 0 else float("nan")}
    return sel["w"].tolist(), rep


def with_genus_rdp(design, genus_by_window: pd.Series, col: str = "genus_rdp"):
    """A copy of ``design`` whose tokens carry ``col``: the classifier genus of the token's window (None when the
    window is unassigned, unclassified or absent)."""
    from sentinel.models.microbe.design import Design

    w = seq_windows(design)
    g = w.map(genus_by_window.dropna()) if len(genus_by_window) else w.map(lambda _: None)
    tok = design.tokens.assign(**{col: design.tokens["seq_id"].map(g).to_numpy()})
    return Design(design.samples, tok, design.sequences, design.holdout_rule, design.includes_holdout)
