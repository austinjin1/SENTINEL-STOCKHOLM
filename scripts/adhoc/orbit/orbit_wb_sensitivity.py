#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Post-look water-body bootstrap sensitivity of the v1 looks (lead ruling O19, row f81c867a13b3; per-seed re-review
C-4; protocol §1 H1, §5, §11.2). Written, tested on the sealed development dry run and hashed BEFORE the claim; its
sha256 is registered under ``orbit_round3/wb_sensitivity_pin``. It runs once, after the frozen scorer has scored the
look, and reads only the sealed predictions (verified against SHA256SUMS). Nothing is predicted.

What it computes, per cell of the look (M2/test: headline, Test-B, pooled; M2U/test: track U):

1. **Water-body sensitivity (C-4).** For every target with at least ``LABEL_FLOOR`` labels, stratum ``all`` and claim
   comparator: the paired MdSA difference SENTINEL − comparator with a water-body cluster bootstrap (B = 2,000,
   percentile; bootstrap seed 1, the validation's own convention in ``scripts/train/orbit_compare.py``, so this is the
   procedure behind row 903323f1393c's ``waterbody_ci``), on exactly the rows of the confirmatory comparison. The
   role-block result is recomputed on the same rows with the same frozen function (``evaluate.paired_mdsa``) and must
   equal the look's own (``scores/paired.csv``; on a real look also the registered rows), or the script refuses. The
   two differ only in the resampling unit (and its bootstrap seed).
2. **Intersection–union per (cell, target).** The IUT p-value is the largest p-value of the three claim comparisons;
   "every CI excludes 0 in SENTINEL's favour" is reported under role blocks (how the look decides) and water bodies.
3. **N-6, Holm across the H2 targets** (TSS, turbidity, Secchi; protocol §1 H2) per cell, on the IUT p-values, under
   role blocks (the H2 rule) and water bodies (sensitivity). A target without an IUT p-value (a declared skip) enters
   the family of 3 with p = 1, so the family size stays 3. A target passes H2 when all three differences are negative
   and its Holm-adjusted IUT p-value is below 0.05.
4. **O20 (N-1).** ``all_seeds_better`` is false in any cell where fewer than all frozen networks are scored. The frozen
   ``score_seeds`` / ``seed_summary`` are re-run on the sealed files and the rule is applied.

Registration (real look only) follows E1 as corrected: every value, and every CI that a metric carries, is validated
finite or declared a skip BEFORE anything is printed or written; one ``n_skipped_cells`` row; rows go to the
experiment ``<look experiment>_wbsens``. The frozen module's E1 helpers are used unchanged.

A real run refuses unless: the FREEZE loads; the look was claimed, sealed and scored under it; the seal verifies; this
file's sha256 was registered before the look's ``look_claimed`` row; and the sensitivity never ran for this look
(registry rows, an O_EXCL lock and an O_EXCL marker).

    python -B scripts/adhoc/orbit/orbit_wb_sensitivity.py --look M2/test        # after the look is scored
    python -B scripts/adhoc/orbit/orbit_wb_sensitivity.py --dry-run-label r3_perseed_check --n-boot 100   # development
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import evaluate as E  # noqa: E402
from sentinel.models.orbit import testlook as TL  # noqa: E402

PIN_EXPERIMENT = "orbit_round3/wb_sensitivity_pin"
RULING = ("docs/preregistration/orbit_round3_lead_rulings_04.md O19 (row f81c867a13b3) and O20; "
          "docs/preregistration/reviews/orbit_v1_perseed_rereview_20261208.md C-4, N-1, N-6")
LABEL = "SENTINEL"
H2_TARGETS = ("tss", "turbidity", "secchi")
ALPHA = 0.05
TOL = 1e-9                       # reproduction check: the same rows give the same numbers; anything else is refused
WB_SEED = 1                      # water-body bootstrap seed of the validation scorer (orbit_compare.py: seed=1)
MARKER, LOCK = "WB_SENSITIVITY.json", "WB_SENSITIVITY.lock"


class SensitivityError(RuntimeError):
    """A precondition of the post-look sensitivity failed; nothing was printed, written or registered."""


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_scorer(repo: Path = REPO):
    """The frozen look module, imported from its file. Its claim-model rule, label floor, per-seed functions, Holm
    and E1 helpers are used unchanged, so this script cannot select rows differently from the look."""
    spec = importlib.util.spec_from_file_location("orbit_test_frozen", repo / "scripts" / "eval" / "orbit_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------- sealed files
def verify_seal(look_dir: Path) -> tuple[Path, str]:
    """``testlook.check_sealed`` without its refusal of a scored look (this runs after scoring): SHA256SUMS unchanged,
    every sealed file unchanged, no unsealed prediction file beside them. Returns (predictions dir, SHA256SUMS sha)."""
    rec = json.loads((look_dir / "PREDICTIONS_SAVED.json").read_text())
    d = Path(rec["dir"])
    if d.resolve() != (look_dir / "predictions").resolve():
        raise SensitivityError(f"the seal names {d}, not {look_dir / 'predictions'}")
    sums = d / "SHA256SUMS"
    if sha256_file(sums) != rec["sha256sums"]:
        raise SensitivityError("SHA256SUMS was modified after the seal")
    listed = set()
    for line in sums.read_text().splitlines():
        s, n = line.split("  ", 1)
        listed.add(n)
        if sha256_file(d / n) != s:
            raise SensitivityError(f"sealed prediction {n} was modified")
    extra = {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file() and f.suffix in TL.PRED_SUFFIXES}
    if extra - listed:
        raise SensitivityError(f"unsealed files beside the sealed predictions: {sorted(extra - listed)[:3]}")
    for need in ("cells.json", "seeds.json"):
        if need not in listed:
            raise SensitivityError(f"{need} is not among the sealed files")
    return d, rec["sha256sums"]


# --------------------------------------------------------------------------------------------- comparisons
def comparisons(pred_dir: Path, ot, *, n_boot: int, label: str = LABEL) -> tuple[pd.DataFrame, list[dict]]:
    """Role-block and water-body paired MdSA per (cell, target, claim comparator), stratum ``all``, on the rows of the
    confirmatory comparison (``orbit_test.score_sealed``: claim-common finite rows, then the comparator's finite
    rows). Returns (table, declared skips); no number is shown here."""
    cells = json.loads((pred_dir / "cells.json").read_text())
    rows, skips = [], []
    for cell in cells:
        P = pd.read_parquet(pred_dir / f"cell_{cell}.parquet")
        blocks, wb = P.block.to_numpy(), P.waterbody.to_numpy()
        for t in D.TARGETS:
            y = P[f"y|{t}"].to_numpy(float)
            n_lab = int(np.isfinite(y).sum())
            if n_lab < ot.LABEL_FLOOR:
                skips.append({"kind": "target_below_label_floor", "cell": f"{cell}:all", "target": t,
                              "n_rows": n_lab, "reason": f"fewer than {ot.LABEL_FLOOR} labelled rows"})
                continue
            preds = {(label if m == ot.SATWQ else m): P[c].to_numpy(float) for c in P.columns
                     if c.startswith(f"pred|{t}|") for m in [c.split("|", 2)[2]]}
            claim = ot._claim_models(preds, label)
            ok = np.isfinite(y)
            for c in claim:                         # = evaluate.score_models(..., compare=claim)'s common rows
                ok &= np.isfinite(preds[c])
            if int(ok.sum()) < E.MIN_COMMON_ROWS:   # score_models refuses the stratum: the look has no pair either
                skips.append({"kind": "stratum_below_floor", "cell": f"{cell}:all", "target": t,
                              "n_rows": int(ok.sum()), "reason": f"fewer than {E.MIN_COMMON_ROWS} common rows"})
                continue
            for comp in [c for c in claim if c not in (label, f"{ot.SATWQ}_mixture_median")]:
                m = ok & np.isfinite(preds[comp])
                base = {"cell": cell, "target": t, "stratum": "all", "comparator": comp,
                        "family": comp.split("[")[0], "n_input": int(ok.sum())}
                if int(m.sum()) < E.MIN_COMMON_ROWS:
                    skips.append({"kind": "comparison_below_floor", "cell": f"{cell}:all", "target": t,
                                  "comparator": comp, "n_rows": int(m.sum()),
                                  "reason": f"fewer than {E.MIN_COMMON_ROWS} common rows"})
                    continue
                rb = E.paired_mdsa(y[m], preds[label][m], preds[comp][m], blocks[m], n_boot=n_boot)
                wr = E.paired_mdsa(y[m], preds[label][m], preds[comp][m], wb[m], n_boot=n_boot, seed=WB_SEED)
                rows.append({**base, "n": rb["n"], "diff": rb["diff"], "rb_ci_low": rb["ci_low"],
                             "rb_ci_high": rb["ci_high"], "rb_p": rb["p_value"], "n_blocks": rb["n_clusters"],
                             "wb_diff": wr["diff"], "wb_ci_low": wr["ci_low"], "wb_ci_high": wr["ci_high"],
                             "wb_p": wr["p_value"], "n_waterbodies": wr["n_clusters"]})
    return pd.DataFrame(rows), skips


def check_reproduction(tab: pd.DataFrame, look_paired: pd.DataFrame, registered: list[dict] | None = None) -> int:
    """The recomputed role-block comparisons must be the look's own, number for number (else the rows differ)."""
    lp = look_paired[(look_paired.stratum == "all") & look_paired.claim_comparator.astype(bool)
                     & look_paired.skipped.isna()]
    if len(lp) != len(tab):
        raise SensitivityError(f"the look scored {len(lp)} confirmatory pairs, this script {len(tab)}")
    key = ["cell", "target", "comparator"]
    j = tab.merge(lp, on=key, how="outer", suffixes=("", "_look"), indicator=True)
    if (j._merge != "both").any():
        raise SensitivityError(f"pairs differ from the look's: {j.loc[j._merge != 'both', key].values.tolist()[:3]}")
    for mine, look in (("diff", "diff_look"), ("rb_ci_low", "ci_low"), ("rb_ci_high", "ci_high"), ("rb_p", "p_value")):
        bad = ~np.isclose(j[mine].to_numpy(float), j[look].to_numpy(float), rtol=0.0, atol=TOL)
        if bad.any():
            raise SensitivityError(f"{mine} differs from the look's {look}: {j.loc[bad, key].values.tolist()[:3]}")
    for mine, look in (("n", "n_look"), ("n_blocks", "n_clusters"), ("n_input", "n_input_look")):
        if (j[mine].astype(int) != j[look].astype(int)).any():
            raise SensitivityError(f"{mine} differs from the look's {look}")
    if (np.abs(j.wb_diff - j["diff"]) > TOL).any():
        raise SensitivityError("the water-body point estimate differs from the role-block one on the same rows")
    if registered is not None:          # real look: the registered confirmatory rows, too
        reg = {(r["split"], r["metric"], r.get("target")): r for r in registered}
        for r in tab.itertuples():
            g = reg.get((f"{r.cell}:all", f"mdsa_diff_vs_{r.comparator}", r.target))
            if g is None:
                raise SensitivityError(f"no registered row for {r.cell}/{r.target}/{r.comparator}")
            got = (g["value"], g["ci_low"], g["ci_high"], (g.get("extra") or {}).get("p_value"))
            want = (r.diff, r.rb_ci_low, r.rb_ci_high, r.rb_p)
            if not all(np.isclose(float(a), float(b), rtol=0.0, atol=TOL) for a, b in zip(got, want)):
                raise SensitivityError(f"registered row differs for {r.cell}/{r.target}/{r.comparator}")
    return int(len(tab))


# --------------------------------------------------------------------------------------------- IUT, Holm, O20
def iut_table(tab: pd.DataFrame, families, skips: list | None = None) -> pd.DataFrame:
    """One row per (cell, target) whose claim comparisons cover each H1 family exactly once (protocol §1: MDN_B, GBM
    imagery + context, location kNN). Otherwise no IUT p-value, and a declared skip ``iut_incomplete``."""
    out = []
    for (cell, t), g in tab.groupby(["cell", "target"], sort=False):
        if sorted(g.family) != sorted(families):
            if skips is not None:
                skips.append({"kind": "iut_incomplete", "cell": f"{cell}:all", "target": t,
                              "reason": f"claim comparisons {sorted(g.family)} do not cover {sorted(families)} once"})
            continue
        out.append({"cell": cell, "target": t, "n_comparisons": int(len(g)),
                    "all_diffs_negative": bool((g["diff"] < 0).all()),
                    "iut_p_roleblock": float(g.rb_p.max()), "iut_p_waterbody": float(g.wb_p.max()),
                    "all_ci_exclude0_roleblock": bool((g.rb_ci_high < 0).all()),
                    "all_ci_exclude0_waterbody": bool((g.wb_ci_high < 0).all()),
                    "components": {c: {"rb_p": float(p), "wb_p": float(q)}
                                   for c, p, q in zip(g.comparator, g.rb_p, g.wb_p)}})
    return pd.DataFrame(out)


def h2_holm(iut: pd.DataFrame, cells, holm, targets=H2_TARGETS, alpha: float = ALPHA) -> pd.DataFrame:
    """Holm across the H2 targets per cell; a target without an IUT p-value enters with p = 1 (family size fixed)."""
    out = []
    for cell in cells:
        sub = iut[iut.cell == cell] if len(iut) else iut
        have = {r.target: r for r in sub.itertuples()} if len(sub) else {}
        for unit in ("roleblock", "waterbody"):
            p = np.array([getattr(have[t], f"iut_p_{unit}") if t in have else 1.0 for t in targets], float)
            adj = holm(p)
            for t, pi, ai in zip(targets, p, adj):
                neg = bool(have[t].all_diffs_negative) if t in have else False
                out.append({"cell": cell, "target": t, "unit": unit, "iut_p": float(pi), "holm_p": float(ai),
                            "in_family": t in have, "all_diffs_negative": neg,
                            "h2_pass": bool(t in have and neg and ai < alpha)})
    return pd.DataFrame(out)


def o20_table(seed_summary: pd.DataFrame, n_frozen: int) -> pd.DataFrame:
    """O20: all_seeds_better is false wherever fewer than all ``n_frozen`` frozen networks were scored."""
    s = seed_summary.copy()
    if not len(s):
        return s.assign(n_frozen=pd.Series(dtype=int), all_seeds_better_o20=pd.Series(dtype=bool))
    s["n_frozen"] = int(n_frozen)
    s["all_seeds_better_o20"] = s.all_seeds_better.astype(bool) & (s.n_seeds.astype(int) == int(n_frozen))
    return s


# --------------------------------------------------------------------------------------------- registration plan
def plan_rows(tab, iut, holm_tab, o20, skips, ot, *, experiment: str, version: str, extra: dict, n_boot: int):
    """Every row and every declared skip, built without printing or writing (E1 as corrected)."""
    common = dict(workstream="M2-orbit", experiment=experiment, data_manifests=[f"orbit_{version}"])
    extra = {**extra, "n_boot": int(n_boot), "ruling": RULING, "e1_rule_file": ot.E1_RULE_FILE,
             "e1_rule_sha256": ot.E1_RULE_SHA256}
    note = "post-look sensitivity (O19), from the sealed predictions only; not a confirmatory statistic"
    planned, skips = [], [dict(s) for s in skips]

    def add(*, ci: bool = False, kind: str = "metric_undefined", **kw):
        base = {"model": kw["model"], "metric": kw["metric"], "cell": kw["split"], "target": kw.get("target")}
        if not ot._fin(kw["value"]) or (ci and not ot._fin(kw.get("ci_low"), kw.get("ci_high"))):
            skips.append({**base, "kind": kind, "reason": "the value or its CI is not finite"})
            return
        planned.append({**common, "notes": note, **kw})

    for r in tab.itertuples():
        add(ci=True, kind="comparison_undefined", model=LABEL, metric=f"mdsa_diff_vs_{r.comparator}_wbci",
            value=float(r.diff), split=f"{r.cell}:all", n=int(r.n), target=r.target, is_baseline=False,
            ci_low=float(r.wb_ci_low), ci_high=float(r.wb_ci_high),
            ci_method=(f"paired water-body cluster bootstrap (B={n_boot}, seed {WB_SEED}), sensitivity "
                       "(protocol §1 H1, §5)"),
            extra={**extra, "p_value": float(r.wb_p), "n_waterbodies": int(r.n_waterbodies),
                   "roleblock": {"ci_low": float(r.rb_ci_low), "ci_high": float(r.rb_ci_high), "p_value": float(r.rb_p),
                                 "n_blocks": int(r.n_blocks)}, "reproduces_look": True})
    for r in iut.itertuples():
        for unit in ("roleblock", "waterbody"):
            add(model=LABEL, metric=f"iut_p_{unit}", value=float(getattr(r, f"iut_p_{unit}")),
                split=f"{r.cell}:all", n=int(r.n_comparisons), target=r.target, is_baseline=False,
                extra={**extra, "all_diffs_negative": bool(r.all_diffs_negative),
                       "all_ci_exclude0": bool(getattr(r, f"all_ci_exclude0_{unit}")),
                       "components": {c: v["rb_p" if unit == "roleblock" else "wb_p"]
                                      for c, v in r.components.items()}})
    for r in holm_tab.itertuples():
        add(model=LABEL, metric=f"h2_holm_p_{r.unit}", value=float(r.holm_p), split=f"{r.cell}:all",
            n=len(H2_TARGETS), target=r.target, is_baseline=False,
            extra={**extra, "iut_p": float(r.iut_p), "in_family": bool(r.in_family), "family": list(H2_TARGETS),
                   "all_diffs_negative": bool(r.all_diffs_negative), "h2_pass": bool(r.h2_pass), "alpha": ALPHA})
    for r in o20.itertuples():
        add(model=f"{LABEL}:seeds", metric=f"all_seeds_better_o20_vs_{r.comparator}",
            value=1.0 if r.all_seeds_better_o20 else 0.0, split=f"{r.cell}:all", n=int(r.n_seeds), target=r.target,
            is_baseline=False, extra={**extra, "n_frozen": int(r.n_frozen), "n_seeds_scored": int(r.n_seeds),
                                      "n_seeds_better": int(r.n_seeds_better),
                                      "all_seeds_better_frozen_code": bool(r.all_seeds_better)})
    kinds: dict[str, int] = {}
    for s in skips:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    head = dict(model=f"{LABEL}:skips", metric=ot.SKIP_METRIC, value=float(len(skips)), split="all_cells",
                n=len(skips), is_baseline=False, **common,
                notes=f"{note}; declared skips of this run: {len(skips)} (by kind: {kinds or 'none'}); E1 as corrected",
                extra={**extra, "skipped_cells": skips, "skip_counts_by_kind": kinds})
    return [head] + planned, skips


# --------------------------------------------------------------------------------------------- preconditions
def _registry(pred) -> list[dict]:
    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    out = []
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                r = json.loads(line)
                if pred(r):
                    out.append(r)
    return out


def _ts(r) -> dt.datetime:
    return dt.datetime.fromisoformat(r["timestamp"])


def require_pinned_before_claim(own_sha: str, look_experiment: str) -> dict:
    """O19: this file's sha256 was registered before the look's claim row."""
    pins = _registry(lambda r: r.get("experiment") == PIN_EXPERIMENT
                     and (r.get("extra") or {}).get("sha256") == own_sha)
    claims = _registry(lambda r: r.get("experiment") == look_experiment and r.get("metric") == "look_claimed")
    if not pins:
        raise SensitivityError(f"O19: sha256 {own_sha[:12]}… of this script is not registered ({PIN_EXPERIMENT})")
    if len(claims) != 1:
        raise SensitivityError(f"{look_experiment}: {len(claims)} look_claimed rows (expected exactly 1)")
    first = min(pins, key=_ts)
    if not _ts(first) < _ts(claims[0]):
        raise SensitivityError(f"O19: the pin row {first['id']} ({first['timestamp']}) is not before the claim "
                               f"({claims[0]['timestamp']})")
    return {"pin_row": first["id"], "pin_timestamp": first["timestamp"], "claim_row": claims[0]["id"],
            "claim_timestamp": claims[0]["timestamp"]}


def _excl(p: Path, rec: dict) -> None:
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)


# --------------------------------------------------------------------------------------------- main
def run(*, look: str, root: str, n_boot: int, freeze: dict | None, out: Path, register: bool, ot=None,
        log_result=None) -> dict:
    """The whole post-look computation; ``freeze`` None = development dry run (never registers)."""
    ot = ot or frozen_scorer()
    look_dir = TL.look_dir(look, root)
    own_sha = sha256_file(Path(__file__))
    for need in ("TEST_LOOK.json", "PREDICTIONS_SAVED.json", "SCORED.json"):
        if not (look_dir / need).is_file():
            raise SensitivityError(f"{look}: {need} is missing — the look is not claimed, sealed and scored")
    if (look_dir / "ABORTED.json").exists():
        raise SensitivityError(f"{look}: the look was aborted")
    claimed, scored = (json.loads((look_dir / f).read_text()) for f in ("TEST_LOOK.json", "SCORED.json"))
    pred_dir, sums_sha = verify_seal(look_dir)
    seeds = json.loads((pred_dir / "seeds.json").read_text())
    pre: dict = {"script_sha256": own_sha, "sealed_sha256sums": sums_sha, "look_dir": str(look_dir)}
    if freeze is not None:
        if claimed.get("freeze_sha256") != freeze["_sha256"] or scored.get("freeze_sha256") != freeze["_sha256"]:
            raise SensitivityError(f"{look}: claimed/scored under another freeze than {freeze['_sha256'][:12]}…")
        art = freeze if look == "M2/test" else freeze["track_u"]
        if [str(c) for c in seeds["checkpoints"]] != [str(c) for c in art["satwq_checkpoints"]]:
            raise SensitivityError("the sealed networks are not the frozen ones")
        n_frozen = len(art["satwq_checkpoints"])
        look_exp = TL.experiment(look, freeze["data_version"])
        version = freeze["data_version"]
        pre.update(require_pinned_before_claim(own_sha, look_exp))
        experiment = f"{look_exp}_wbsens"
        if TL.registry_rows(experiment) or (look_dir / MARKER).exists():
            raise SensitivityError(f"{look}: the sensitivity already ran ({experiment}) — it runs once")
        registered = _registry(lambda r: r.get("experiment") == look_exp
                               and str(r.get("metric", "")).startswith("mdsa_diff_vs_")
                               and str(r.get("split", "")).endswith(":all") and r.get("model") == LABEL)
    else:
        n_frozen, version = int(seeds["n_seeds"]), "dryrun"
        experiment, registered = "dryrun (not registered)", None
    if n_frozen != int(seeds["n_seeds"]):
        raise SensitivityError(f"seeds.json names {seeds['n_seeds']} networks, the freeze {n_frozen}")
    lock = None
    if register:
        lock = look_dir / LOCK
        try:
            _excl(lock, {"pid": os.getpid(), "started": dt.datetime.now().isoformat(timespec="seconds")})
        except FileExistsError as e:
            raise SensitivityError(f"{lock} exists — a run holds the look or crashed (inspect it; it is never "
                                   "taken over)") from e
    # ---- computation (nothing shown yet)
    tab, skips = comparisons(pred_dir, ot, n_boot=n_boot)
    n_rep = check_reproduction(tab, pd.read_csv(look_dir / "scores" / "paired.csv", float_precision="round_trip"),
                               registered)
    iut = iut_table(tab, ot.H1_FAMILIES, skips)
    cells = list(json.loads((pred_dir / "cells.json").read_text()))
    hol = h2_holm(iut, cells, ot.holm)
    seed_tab, seed_sk = ot.score_seeds(pred_dir, label=LABEL)
    o20 = o20_table(ot.seed_summary(seed_tab), n_frozen)
    for s in seed_sk:
        skips.append({**s, "kind": s.get("kind", "per_seed_not_sealed")})
    extra = {"look": look, "freeze_sha256": None if freeze is None else freeze["_sha256"], **pre,
             "n_reproduced_pairs": n_rep}
    planned, skips = plan_rows(tab, iut, hol, o20, skips, ot, experiment=experiment, version=version, extra=extra,
                               n_boot=n_boot)
    ot.validate_planned(planned)                 # E1: refused here, before anything is shown, on a programming error
    # ---- outputs (after validation)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "comparisons.csv", index=False)
    iut.drop(columns=["components"], errors="ignore").to_csv(out / "iut.csv", index=False)
    hol.to_csv(out / "h2_holm.csv", index=False)
    o20.to_csv(out / "o20.csv", index=False)
    (out / "skips.json").write_text(json.dumps(skips, indent=1, default=str))
    pd.set_option("display.width", 250)
    if len(tab):
        print(tab[["cell", "target", "comparator", "n", "diff", "rb_ci_low", "rb_ci_high", "rb_p", "n_blocks",
                   "wb_ci_low", "wb_ci_high", "wb_p", "n_waterbodies"]].round(4).to_string(index=False))
    if len(iut):
        print(iut.drop(columns=["components"]).round(4).to_string(index=False))
    if len(hol):
        print(hol.round(4).to_string(index=False))
    if len(o20):
        print(o20.to_string(index=False))
    print(f"declared skips: {len(skips)}; planned rows: {len(planned)}; reproduced role-block pairs: {n_rep}")
    n_written = 0
    if register:
        n_written = ot.write_registration(planned, log_result)
        _excl(look_dir / MARKER, {"experiment": experiment, "n_rows": n_written, **pre,
                                  "finished": dt.datetime.now().isoformat(timespec="seconds")})
        lock.unlink(missing_ok=True)
    return {"experiment": experiment, "n_planned": len(planned), "n_written": n_written, "n_skips": len(skips),
            "n_reproduced_pairs": n_rep, "out": str(out), **pre}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--look", default="M2/test", choices=list(TL.LOOKS))
    ap.add_argument("--dry-run-label", default=None, help="development: a sealed dry run under test_looks_dryrun/")
    ap.add_argument("--n-boot", type=int, default=E.N_BOOT, help=f"dry run only; a real look uses {E.N_BOOT}")
    ap.add_argument("--out", default=None, help="dry run only: output directory")
    a = ap.parse_args(argv)
    if a.dry_run_label:
        if a.look != "M2/test":
            raise SystemExit("the dry run covers the M2/test code path")
        root = f"{TL.DRYRUN_ROOT}/{a.dry_run_label}"
        out = Path(a.out) if a.out else TL.look_dir(a.look, root) / "sensitivity_dryrun"
        res = run(look=a.look, root=root, n_boot=a.n_boot, freeze=None, out=out, register=False)
    else:
        if a.n_boot != E.N_BOOT or a.out:
            raise SystemExit(f"a real look uses B = {E.N_BOOT} and writes beside the look")
        from sentinel.models.orbit import guard

        freeze = guard.load_freeze()          # ONLY FREEZE_orbit.json, as the look itself
        res = run(look=a.look, root=TL.ROOT, n_boot=E.N_BOOT, freeze=freeze,
                  out=TL.look_dir(a.look, TL.ROOT) / "sensitivity", register=True)
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
