# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Project Round 3 (Dec 2026), entry 23 (stamp row ``fd1847aa7d3f``): descriptive development arms of SENTINEL-Lite.

* ``r3dec_cf_mt`` (§23.4): the ``context_free`` network and configuration with the anchor replaced by **S8**
  (GBM-parity-MT, ``tabular.fit_predict_s8``), cross-fitted by a **nested** split. The outer folds are the frozen
  anchor folds (``tabular.folds``, by water body). For each outer fold k, S8 is refitted on the other folds,
  including its own out-of-fold first stage, and predicts fold k. Evaluation rows get the mean of the 5 outer-fold
  predictions. No teacher value of any evaluation row is used: S8's teacher columns for evaluation rows are GBM
  predictions from the 98 parity features.
* Per-seed rows (§23.9): validation scores of single seeds re-scored by the frozen scorer (``harness.score_block``)
  from the saved per-seed prediction files of an arm. No model is run.

Every registry row written under project Round 3 before the independent ``litev2`` review passes carries
``extra.pre_review = true`` and the sha256 of the code-pin entry it ran under (rulings part 3, P3-1).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from . import labels2b as L
from . import rows as RW
from . import tabular as T

WS = "lite"
N_OUTER = 5
CODEPIN_DIR = paths.REPO_ROOT / "docs" / "preregistration"
EXPERIMENT = {"national_val": "lite_r3dec/val_national", "val_p2": "lite_r3dec/val_p2"}
PER_SEED_EXPERIMENT = {"national_val": "lite_r3dec/val_national_per_seed", "val_p2": "lite_r3dec/val_p2_per_seed"}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def current_codepin() -> tuple[Path, str]:
    """The newest code-pin entry ``lite_r3dec_codepin_NN.json`` and its sha256 (the entry a run is under)."""
    fs = sorted(CODEPIN_DIR.glob("lite_r3dec_codepin_*.json"))
    if not fs:
        raise RuntimeError("no code-pin entry exists: register one (scripts/train/lite_r3dec_codepin.py) first")
    return fs[-1], sha256_file(fs[-1])


def verify_codepin(pin_file: Path) -> dict:
    """Every file named in the code-pin entry must still have its pinned sha256; returns the entry."""
    rec = json.loads(Path(pin_file).read_text())
    bad = [f for f, h in rec["files"].items() if sha256_file(paths.REPO_ROOT / f if not f.startswith("/") else f) != h]
    if bad:
        raise RuntimeError(f"{len(bad)} file(s) differ from code-pin entry {Path(pin_file).name}: {bad[:5]}")
    return rec


def pre_review_extra(pin_file: Path, pin_sha: str) -> dict:
    return {"pre_review": True, "code_pin": Path(pin_file).name, "code_pin_sha256": pin_sha,
            "entry": "lite_round3_amendment.md (entry 23)", "stamp_row": "fd1847aa7d3f", "descriptive": True}


# --------------------------------------------------------------------------- r3dec_cf_mt: nested S8 anchors
def s8_nested(tr: pd.DataFrame, Xtr: pd.DataFrame, teacher: pd.DataFrame, Xev: dict[str, pd.DataFrame],
              log=print) -> dict:
    """``{'train': out-of-fold S8 for the training rows (outer folds), '<block>': mean of the outer-fold S8
    predictions for each evaluation frame, 'info': ...}``; columns = ``labels2b.TARGETS``."""
    Y = tr[list(RW.Y_COLS)].reset_index(drop=True)
    wb = tr["water_body"].astype(str).to_numpy()
    fold = T.folds(wb)
    X = Xtr.reset_index(drop=True)
    te = teacher.reset_index(drop=True)
    train = pd.DataFrame(np.nan, index=range(len(tr)), columns=list(L.TARGETS))
    acc: dict[str, list[pd.DataFrame]] = {b: [] for b in Xev}
    sizes = {b: len(x) for b, x in Xev.items()}
    info = {"outer_folds": N_OUTER, "fold_rule": "tabular.folds (sha256 of the water body, mod 5)",
            "rows_per_fold": {}}
    for k in range(N_OUTER):
        inn, ho = fold != k, fold == k
        info["rows_per_fold"][k] = int(ho.sum())
        if not ho.any():
            continue
        frames = [X.loc[ho].reset_index(drop=True)] + [x.reset_index(drop=True) for x in Xev.values()]
        Xe = pd.concat(frames, ignore_index=True)
        preds, _ = T.fit_predict_s8(X.loc[inn].reset_index(drop=True), Y.loc[inn].reset_index(drop=True), wb[inn],
                                    te.loc[inn].reset_index(drop=True), Xe)
        n_ho = int(ho.sum())
        for t in L.TARGETS:
            if t in preds:
                train.loc[ho, t] = np.asarray(preds[t], float)[:n_ho]
        off = n_ho
        for b, n in sizes.items():
            acc[b].append(pd.DataFrame({t: np.asarray(preds[t], float)[off:off + n] for t in L.TARGETS if t in preds}))
            off += n
        log(f"S8 nested: outer fold {k} done ({n_ho} held-out training rows)")
    out = {"train": train, "info": info}
    for b, parts in acc.items():
        out[b] = sum(parts) / len(parts)
    return out


def write_anchor_tables(run_dir: Path, tabs: dict, uids: dict) -> dict:
    """Anchor tables (with uid) written once; returns {file: sha256}."""
    shas = {}
    for name, df in tabs.items():
        if name == "info":
            continue
        f = run_dir / f"anchors_{name}.parquet"
        if f.exists():
            raise RuntimeError(f"{f} exists; anchor tables are written once")
        df.assign(uid=np.asarray(uids[name]).astype(str)).to_parquet(f, index=False)
        shas[f.name] = sha256_file(f)
    (run_dir / "anchors_sha256.json").write_text(json.dumps(shas, indent=1))
    return shas


def load_anchor_table(run_dir: Path, name: str, uids) -> pd.DataFrame:
    """An anchor table of ``run_dir``, checked against its written sha256 and aligned with ``uids``."""
    f = run_dir / f"anchors_{name}.parquet"
    want = json.loads((run_dir / "anchors_sha256.json").read_text())[f.name]
    if sha256_file(f) != want:
        raise RuntimeError(f"{f} differs from the sha256 written with it")
    df = pd.read_parquet(f)
    if df["uid"].astype(str).tolist() != pd.Series(uids).astype(str).tolist():
        raise RuntimeError(f"{f.name} is not aligned with the rows")
    return df[list(L.TARGETS)].reset_index(drop=True)


# --------------------------------------------------------------------------- per-seed rows of saved predictions
def per_seed_scores(pred_file: Path, block: str) -> dict:
    """Frozen-scorer scores of one saved per-seed prediction file (``harness.save_predictions`` layout)."""
    from . import harness as H

    df = pd.read_parquet(pred_file)
    preds = {c[2:]: df[c].to_numpy(float) for c in df.columns if c.startswith("p_")}
    sig = {c[2:]: df[c].to_numpy(float) for c in df.columns if c.startswith("s_")}
    return H.score_block(block, df, preds, sig or None)
