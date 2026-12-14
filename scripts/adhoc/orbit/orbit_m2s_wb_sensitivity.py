#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Post-look water-body bootstrap sensitivity of the look ``M2S/test`` (lead ruling O19, extended to M2S by O30 F2 in
``docs/preregistration/orbit_round3_lead_rulings_07.md``; arch-v2 amendment §6.2: "the paired role-block bootstrap
... (B = 2,000; the water-body bootstrap is a sensitivity)"). It is the M2S analogue of the pinned v1 script
``scripts/adhoc/orbit/orbit_wb_sensitivity.py``. It is written, tested on the sealed development dry run and hashed
BEFORE the M2S claim, and its sha256 is registered under ``orbit_round3/m2s_wb_sensitivity_pin``
(``scripts/adhoc/orbit/orbit_r3_m2s_wbsens_pin.py``). It runs once, after the frozen scorer
(``scripts/eval/orbitv2_test_s.py``) has scored the look. It reads only the sealed predictions, verified against
SHA256SUMS: the bytes it parses are the bytes it hashed. Nothing is predicted.

What it computes, on the lake cell's PRIMARY analysis (``claims.primary_rows`` with the freeze's
``test_s_primary_cell``; all rows when the §1.6 decision is ``all_rows``):

1. **Water-body sensitivity.** Every endpoint (family, target, arm) of ``claims.FAMILIES`` with arms v1 and v2, against
   every claim comparator of its family. The look's own function ``claims.endpoint`` is called twice on exactly the
   endpoint rows of the look (``claims.endpoint_rows``):
   - once as the look calls it: role blocks, ``claims.SEED``;
   - once with the ``block`` column replaced by ``waterbody``, with bootstrap seed 1 (``WB_SEED``, the v1 convention
     of ``scripts/train/orbit_compare.py``).
   So the paired function (``claims.paired``, B, percentile CI, +1-corrected p), the common-row rule and the member
   columns are the same. The two runs differ only in the resampling unit and its seed. The point estimates, row counts
   and the per-seed rule must be identical between the two, or the script refuses.
2. **Reproduction check.** The role-block run must equal the look's sealed scores in ``scores/endpoints.csv``,
   primary analysis, row for row:
   - within 1e-9: ``diff, ci_low, ci_high, p_value, p_iu, p_holm, mdsa_arm, mdsa_comparator``;
   - exactly: counts, status, labels, Holm decisions and the per-seed result.
   On a real look it must also equal the registered ``mdsa_diff_vs_*`` rows. Otherwise the script refuses before
   anything is shown.
3. **IUT and Holm.** For each (target, arm), the IUT p is the largest p over the family's claim comparators. It
   counts only when every point difference favours the arm (R-17a). Holm runs within each family with its fixed
   divisor (``claims.holm``, ``FAMILIES[...]["divisor"]``: 2, 6, 32), over the hypotheses the freeze's
   ``power_status`` makes confirmatory, under role blocks and under water bodies. A descriptive endpoint gets no Holm
   value. Track N carries no SENTINEL claim (A1 failed its kill criterion; O30 F7/F8). It is not scored for an arm:
   one declared skip per target, and any Track N arm, or a confirmatory Track N status, is refused. The §15.1 label
   rule is reported for each unit, with R-6's last clause (``lookextra.r6_labels``) applied to both.
4. **O20 analogue (O30 F2).** The per-seed / per-unit rule (R-17) is recomputed from the sealed member columns, as
   the look does. A missing member column, or a network count other than the freeze's, is refused.
   ``per_seed_rule_o20`` is true only if every frozen member was scored and the rule holds.

Registration, on a real look only, follows E1 as corrected (``lookextra.Registration``). Every row is validated first:
a finite value and CI, or a declared skip, and keys accepted by ``log_result``. Only then is anything printed or
written. Exactly one ``n_skipped_cells`` row is written, to the experiment ``<look experiment>_wbsens``
(``orbit_TEST_S_dev_v5m_wbsens``).

A real run refuses unless:
- ``looks.load_freeze()`` loads the M2S FREEZE;
- the look was claimed, sealed and scored under it (markers and registry rows);
- the seal verifies;
- this file's sha256 was pinned before the look's ``look_claimed`` row, against the freeze's candidate;
- the sensitivity never ran (registry rows, an O_EXCL lock, an O_EXCL marker, an absent output folder).

    python -B scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py                    # real look, after scoring
    python -B scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py --dry-run-label m2s_dry2_20261214 \\
        --candidate <candidate the dry run used>      # development: validation rows, registers nothing
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import re
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import log_result as _registry_log_result
from sentinel.models.orbit_v2 import claims as CL
from sentinel.models.orbit_v2 import lookextra as LX
from sentinel.models.orbit_v2 import looks as LK
from sentinel.models.orbit_v2 import train as TR

LOOK = LK.LOOKS[0]
PIN_EXPERIMENT = "orbit_round3/m2s_wb_sensitivity_pin"
RULING = ("docs/preregistration/orbit_round3_lead_rulings_04.md O19, O20; "
          "docs/preregistration/orbit_round3_lead_rulings_07.md O30 F2, F7/F8; "
          "docs/preregistration/orbit_arch_v2_amendment.md §6.2")
TOL = 1e-9                     # reproduction: the same rows and draws give the same numbers; anything else is refused
WB_SEED = 1                    # water-body bootstrap seed (v1 convention, scripts/train/orbit_compare.py: seed=1)
UNITS = ("roleblock", "waterbody")
NO_ARM_FAMILY = "TrackN"       # O30 F7/F8: comparators only, no SENTINEL claim
SCOPE_FAMILIES = tuple(f for f in CL.FAMILIES if f != NO_ARM_FAMILY)
MARKER, LOCK, OUT_NAME = "WB_SENSITIVITY.json", "WB_SENSITIVITY.lock", "wbsens"
SCRIPT_MODEL = "orbit_m2s_wb_sensitivity"
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
NUM_FIELDS = ("diff", "ci_low", "ci_high", "p_value", "p_iu", "p_holm", "mdsa_arm", "mdsa_comparator")
INT_FIELDS = ("n", "n_labelled", "n_dropped_nonfinite", "n_blocks", "divisor")
EXACT_FIELDS = ("status", "confirmatory", "all_favour", "per_seed_passed", "label")


class SensitivityError(RuntimeError):
    """A precondition of the post-look sensitivity failed; nothing was printed, written or registered."""


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


_LOOK_MOD = None


def look_module():
    """The look script itself (cell names, the dry-run stand-in freeze), imported from its file once."""
    global _LOOK_MOD
    if _LOOK_MOD is None:
        spec = importlib.util.spec_from_file_location("orbitv2_test_s_frozen", REPO / "scripts/eval/orbitv2_test_s.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _LOOK_MOD = mod
    return _LOOK_MOD


def _finite(*xs) -> bool:
    try:
        return all(x is not None and math.isfinite(float(x)) for x in xs)
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------------------------- sealed files
def verify_seal(look_dir: Path, required: list) -> tuple[Path, str, dict]:
    """``looks.check_sealed`` without its refusal of a scored look (this runs after scoring):
    - SHA256SUMS is unchanged and every listed file matches it;
    - no unsealed prediction file sits beside them;
    - the seal's required columns equal the freeze's ``looks.sealed_columns``, and every cell table holds them.
    Returns (predictions dir, SHA256SUMS sha256, {name: sha256})."""
    rec = json.loads((look_dir / "PREDICTIONS_SAVED.json").read_text())
    d = Path(rec["dir"])
    if d.resolve() != (look_dir / "predictions").resolve():
        raise SensitivityError(f"the seal names {d}, not {look_dir / 'predictions'}")
    sums = d / "SHA256SUMS"
    if not sums.is_file() or sha256_file(sums) != rec.get("sha256sums"):
        raise SensitivityError("SHA256SUMS is missing or was modified after the seal")
    listed = {}
    for line in sums.read_text().splitlines():
        s, n = line.split("  ", 1)
        listed[n] = s
        if not (d / n).is_file() or sha256_file(d / n) != s:
            raise SensitivityError(f"sealed prediction {n} was modified or removed")
    extra = {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file() and f.suffix in LK.PRED_SUFFIXES}
    if extra - set(listed):
        raise SensitivityError(f"unsealed files beside the sealed predictions: {sorted(extra - set(listed))[:3]}")
    if list(rec.get("required_columns") or []) != list(required):
        raise SensitivityError("the seal's required columns are not the freeze's sealed_columns (R-17)")
    try:
        LK.check_prediction_columns(d, required)
    except Exception as e:
        raise SensitivityError(f"sealed tables lack required columns: {e}") from e
    return d, rec["sha256sums"], listed


def read_sealed_table(pred_dir: Path, name: str, listed: dict) -> pd.DataFrame:
    """The sealed table ``name``, parsed from the very bytes whose sha256 equals SHA256SUMS (no re-open)."""
    if name not in listed:
        raise SensitivityError(f"{name} is not among the sealed files")
    raw = (pred_dir / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != listed[name]:
        raise SensitivityError(f"sealed prediction {name} was modified")
    return pd.read_parquet(io.BytesIO(raw))


def check_member_columns(tab: pd.DataFrame, sealed_models: dict) -> dict:
    """O20 analogue (O30 F2): every frozen member of each arm is sealed, and no other member is: v1 = exactly the
    frozen ``v1_networks`` single networks; v2 = its 3 seed units and 9 single networks (``looks.member_columns``)."""
    n1 = int(sealed_models["v1_networks"])
    want_v1 = {f"{LK.V1_MODEL}@s{i}" for i in range(n1)}
    have_v1 = {c for c in tab.columns if c.startswith(f"{LK.V1_MODEL}@")}
    want_v2 = set(LK.member_columns(LK.V2_MODEL)) - {LK.V2_MODEL}
    have_v2 = {c for c in tab.columns if c.startswith(f"{LK.V2_MODEL}@")}
    miss = sorted((want_v1 - have_v1) | (want_v2 - have_v2) | ({LK.V1_MODEL, LK.V2_MODEL} - set(tab.columns)))
    if miss:
        raise SensitivityError(f"O20: member columns missing from the sealed table: {miss[:6]} ({len(miss)})")
    other = sorted((have_v1 - want_v1) | (have_v2 - want_v2))
    if other:
        raise SensitivityError(f"O20: sealed member columns not in the freeze: {other[:6]}")
    return {LK.V1_MODEL: {"rule": "every frozen single network (R-17, v1)", "n_frozen": n1},
            LK.V2_MODEL: {"rule": "each seed unit (R-17, units.per_seed_rule)", "n_frozen": len(TR.UNITS)}}


# --------------------------------------------------------------------------------------------- computation
def expected_counts(power_status: dict) -> tuple[dict, dict]:
    """(n_hypotheses, not_confirmatory) per family as the look reports them, from the freeze's statuses."""
    n_h, notc = {}, {}
    for name, fam in CL.FAMILIES.items():
        arms = [] if name == NO_ARM_FAMILY else list(fam["arms"])
        k = len(fam["comparators"]) if fam["form"] == "element" else 1
        conf = [t for t in fam["targets"] if CL.target_status(power_status, name, t) in CL.CONFIRMATORY]
        n_h[name] = len(conf) * len(arms) * k
        notc[name] = sorted(t for t in fam["targets"] if arms and t not in conf)
    return n_h, notc


def _pairs_of(e: dict) -> dict:
    return {c: dict(v) for c, v in (e.get("pairs") or {}).items()}


def endpoints(rows: pd.DataFrame, power_status: dict, sealed_models: dict, *, n_boot: int) -> tuple[dict, list]:
    """{(family, target, arm): {"roleblock": endpoint, "waterbody": endpoint, ...}} and the declared skips. Both
    units come from ``claims.endpoint`` on the same endpoint rows; only ``block`` (-> waterbody) and the seed differ."""
    n1, ends, skips = int(sealed_models["v1_networks"]), {}, []
    if sealed_models.get("track_n"):
        raise SensitivityError("a Track N arm is sealed, but Track N carries no SENTINEL claim (O30 F7/F8)")
    for name, fam in CL.FAMILIES.items():
        if name == NO_ARM_FAMILY:
            for t in fam["targets"]:
                st = CL.target_status(power_status, name, t)
                if st in CL.CONFIRMATORY:
                    raise SensitivityError(f"Track N {t} is {st!r} in the freeze; O30 F7/F8 give it no SENTINEL claim")
                skips.append({"kind": "no_sentinel_claim", "cell": f"{name}/{t}",
                              "reason": f"Track N: comparators only, no arm scored (status {st!r}; O30 F7/F8)"})
            continue
        for t in fam["targets"]:
            st = CL.target_status(power_status, name, t)
            g = CL.endpoint_rows(rows, t, fam["stratum"])
            wb = g["waterbody"]
            if wb.isna().any() or (wb.astype(str).str.strip() == "").any():
                raise SensitivityError(f"{name}/{t}: a sealed endpoint row has no water body")
            gw = g.assign(block=wb.astype(str).to_numpy())
            for arm in fam["arms"]:
                rb = CL.endpoint(g, arm, fam["comparators"], n1, n_boot=n_boot, seed=CL.SEED)
                wr = CL.endpoint(gw, arm, fam["comparators"], n1, n_boot=n_boot, seed=WB_SEED)
                for k in ("n_labelled", "n", "n_dropped_nonfinite", "evaluable", "all_favour"):
                    if rb[k] != wr[k]:
                        raise SensitivityError(f"{name}/{t}/{arm}: {k} differs between the two units")
                if rb["per_seed"] != wr["per_seed"]:
                    raise SensitivityError(f"{name}/{t}/{arm}: the per-seed rule differs between the two units")
                for c in rb["pairs"]:
                    if abs(rb["pairs"][c]["diff"] - wr["pairs"][c]["diff"]) > TOL or \
                            rb["pairs"][c]["n"] != wr["pairs"][c]["n"]:
                        raise SensitivityError(f"{name}/{t}/{arm}/{c}: the water-body point estimate or rows differ")
                if not rb["evaluable"]:
                    skips.append({"kind": "endpoint_not_evaluable", "cell": f"{name}/{t}/{arm}",
                                  "reason": f"no common row with every model finite (n_labelled={rb['n_labelled']})"})
                ends[name, t, arm] = {"family": name, "target": t, "arm": arm, "status": st,
                                      "confirmatory": st in CL.CONFIRMATORY, "comparators": list(fam["comparators"]),
                                      "roleblock": rb, "waterbody": wr}
    return ends, skips


def family_holm(ends: dict, name: str, unit: str) -> dict:
    """Holm within family ``name`` with its FIXED divisor, over its confirmatory hypotheses, under ``unit``.
    iu form: one hypothesis per (target, arm), p counted only if every point difference favours the arm;
    element form (K-1): one per (target, comparator, arm), p counted only if that difference favours the arm."""
    fam, pvals = CL.FAMILIES[name], {}
    for (f, t, arm), e in ends.items():
        if f != name or not e["confirmatory"]:
            continue
        u = e[unit]
        if fam["form"] == "iu":
            pvals[t, arm] = u["p_counted"]
        else:
            for c in fam["comparators"]:
                pr = u["pairs"].get(c)
                pvals[t, c, arm] = pr["p_value"] if pr and pr["diff"] < 0 else 1.0
    return CL.holm(pvals, fam["divisor"]) if pvals else {}


def label_rule(ends: dict, holms: dict, unit: str) -> dict:
    """{family: [(target, arm)]} meeting §6.2 under ``unit`` (``claims.family``'s rule): every adjusted p < 0.05,
    every point difference favours the arm, the per-seed rule, no dropped row."""
    out = {name: [] for name in CL.FAMILIES}
    for (name, t, arm), e in ends.items():
        if not e["confirmatory"]:
            continue
        hm = holms[name, unit]
        keys = [(t, arm)] if CL.FAMILIES[name]["form"] == "iu" else [(t, c, arm) for c in CL.FAMILIES[name]["comparators"]]
        u = e[unit]
        if (all(hm[k]["rejected"] for k in keys) and u["all_favour"] and u["per_seed"].get("passed")
                and u["n_dropped_nonfinite"] == 0):
            out[name].append((t, arm))
    return out


def r6_apply(labels: dict, ends: dict, sd_rows: pd.DataFrame, power_status: dict, sealed_models: dict,
             primary_cell: str, *, n_boot: int) -> tuple[dict, list, dict]:
    """R-6's last clause (``lookextra.r6_labels``), applied to a label set. The scene-disjoint endpoints are computed
    by ``claims.endpoint`` on the look's sensitivity rows, for the confirmatory endpoints only (point estimates
    decide; role blocks and the look's seed, as the look computes them). Returns (kept, removed, sd endpoints)."""
    n1 = int(sealed_models["v1_networks"])
    prim, sd, sd_ends = {}, {}, {}
    for name in CL.FAMILIES:
        prim[name] = {"labels": list(labels.get(name, [])), "endpoints": {}}
        sd[name] = {"endpoints": {}}
    for (name, t, arm), e in ends.items():
        if not e["confirmatory"]:
            continue
        prim[name]["endpoints"][t, arm] = {"comparators": e["comparators"]}
        if primary_cell == LX.ALL_ROWS:
            g = CL.endpoint_rows(sd_rows, t, CL.FAMILIES[name]["stratum"])
            sd_ends[name, t, arm] = CL.endpoint(g, arm, e["comparators"], n1, n_boot=n_boot, seed=CL.SEED)
            sd[name]["endpoints"][t, arm] = sd_ends[name, t, arm]
    kept, removed = LX.r6_labels(prim, sd, primary_cell)
    return kept, removed, sd_ends


def analyse(lake: pd.DataFrame, freeze: dict, *, n_boot: int) -> dict:
    """Everything this script reports, from the sealed lake table (nothing shown or written here)."""
    sm, ps, primary = freeze["sealed_models"], freeze["power_status"], freeze["test_s_primary_cell"]
    members = check_member_columns(lake, sm)
    rows = CL.primary_rows(lake, primary)
    ends, skips = endpoints(rows, ps, sm, n_boot=n_boot)
    holms = {(name, unit): family_holm(ends, name, unit) for name in SCOPE_FAMILIES for unit in UNITS}
    sd_rows = CL.primary_rows(lake, primary, sensitivity=True)
    labels, r6 = {}, {}
    sd_ends = {}
    for unit in UNITS:
        lab = label_rule(ends, holms, unit)
        labels[unit], r6[unit], sd_ends = r6_apply(lab, ends, sd_rows, ps, sm, primary, n_boot=n_boot)
    # ---- tables
    pair_rows, end_rows, holm_rows, o20_rows = [], [], [], []
    for (name, t, arm), e in ends.items():
        fam = CL.FAMILIES[name]
        rb, wr = e["roleblock"], e["waterbody"]
        lab = {u: (t, arm) in labels[u].get(name, []) for u in UNITS}
        hm = {u: holms[name, u] for u in UNITS}
        base = {"analysis": "primary", "family": name, "divisor": fam["divisor"], "target": t, "arm": arm,
                "status": e["status"], "confirmatory": e["confirmatory"], "n": rb["n"], "n_labelled": rb["n_labelled"],
                "n_dropped_nonfinite": rb["n_dropped_nonfinite"], "n_blocks": rb["n_blocks"],
                "n_waterbodies": wr["n_blocks"], "evaluable": rb["evaluable"], "mdsa_arm": rb["mdsa"].get(arm),
                "all_favour": rb["all_favour"], "per_seed_passed": bool(rb["per_seed"].get("passed")),
                "label": lab["roleblock"] if e["confirmatory"] else False}
        end_rows.append({**base, "p_iu_roleblock": rb["p_iu"], "p_iu_waterbody": wr["p_iu"],
                         "p_counted_roleblock": rb["p_counted"], "p_counted_waterbody": wr["p_counted"],
                         "label_waterbody": lab["waterbody"] if e["confirmatory"] else False})
        for c in e["comparators"]:
            a, b = rb["pairs"].get(c, {}), wr["pairs"].get(c, {})
            key = "iu" if fam["form"] == "iu" else c
            hk = (t, arm) if fam["form"] == "iu" else (t, c, arm)
            h_rb, h_wb = hm["roleblock"].get(hk, {}), hm["waterbody"].get(hk, {})
            pair_rows.append({**base, "comparator": c, "mdsa_comparator": rb["mdsa"].get(CL.cmp_col(c)),
                              "p_iu": rb["p_iu"], "diff": a.get("diff"), "ci_low": a.get("ci_low"),
                              "ci_high": a.get("ci_high"), "p_value": a.get("p_value"), "p_holm": h_rb.get("p_holm"),
                              "rejected": h_rb.get("rejected"), "wb_diff": b.get("diff"), "wb_ci_low": b.get("ci_low"),
                              "wb_ci_high": b.get("ci_high"), "wb_p_value": b.get("p_value"),
                              "wb_p_iu": wr["p_iu"], "wb_p_holm": h_wb.get("p_holm"), "wb_rejected": h_wb.get("rejected"),
                              "holm_key": key})
        for unit in UNITS:
            for hk, h in hm[unit].items():
                if hk[0] == t and hk[-1] == arm:
                    holm_rows.append({"family": name, "divisor": fam["divisor"], "form": fam["form"], "unit": unit,
                                      "target": t, "arm": arm, "comparator": hk[1] if len(hk) == 3 else "iu",
                                      "n_hypotheses": len(hm[unit]), **h})
        ps_ = rb["per_seed"]
        n_frozen = members[arm]["n_frozen"]
        n_scored = len(ps_.get("unit_scores", [])) if arm == LK.V2_MODEL else int(ps_.get("n_networks", 0))
        o20_rows.append({"family": name, "target": t, "arm": arm, "rule": members[arm]["rule"],
                         "n_frozen": n_frozen, "n_scored": n_scored, "k_networks": ps_.get("k_networks"),
                         "n_networks": ps_.get("n_networks"), "passed_frozen_code": bool(ps_.get("passed")),
                         "per_seed_rule_o20": bool(ps_.get("passed")) and n_scored == n_frozen,
                         "sentence": ps_.get("sentence")})
    return {"ends": ends, "holms": holms, "labels": labels, "r6_removed": r6, "sd_ends": sd_ends, "skips": skips,
            "pairs": pd.DataFrame(pair_rows), "endpoints": pd.DataFrame(end_rows), "holm": pd.DataFrame(holm_rows),
            "o20": pd.DataFrame(o20_rows)}


# --------------------------------------------------------------------------------------------- reproduction
def _same_num(a, b) -> bool:
    fa, fb = _finite(a), _finite(b)
    if not fa and not fb:
        return True
    return fa and fb and abs(float(a) - float(b)) <= TOL


def _as_bool(x):
    if isinstance(x, str):
        return {"true": True, "false": False}.get(x.strip().lower(), x)
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return bool(x)


def check_reproduction(res: dict, look_endpoints: pd.DataFrame, scored: dict, freeze: dict,
                       registered: list | None = None, split_of=None) -> int:
    """The role-block run must be the look's own, row for row (primary analysis); else the rows or draws differ."""
    le = look_endpoints[look_endpoints["analysis"] == "primary"]
    if (le["family"] == NO_ARM_FAMILY).any():
        raise SensitivityError("the look scored a Track N arm; O30 F7/F8 give Track N no SENTINEL claim")
    le = le[le["family"].isin(SCOPE_FAMILIES)]
    mine = res["pairs"]
    key = ["family", "target", "arm", "comparator"]
    if le.duplicated(key).any() or mine.duplicated(key).any():
        raise SensitivityError("duplicate endpoint rows")
    j = mine.merge(le, on=key, how="outer", suffixes=("", "_look"), indicator=True)
    if (j["_merge"] != "both").any():
        raise SensitivityError(f"pairs differ from the look's: {j.loc[j._merge != 'both', key].values.tolist()[:3]}")
    for f in NUM_FIELDS:
        bad = [i for i, (a, b) in enumerate(zip(j[f], j[f + "_look"])) if not _same_num(a, b)]
        if bad:
            raise SensitivityError(f"{f} differs from the look's: {j.loc[bad, key].values.tolist()[:3]}")
    for f in INT_FIELDS:
        if (j[f].astype(int).to_numpy() != j[f + "_look"].astype(int).to_numpy()).any():
            raise SensitivityError(f"{f} differs from the look's")
    for f in EXACT_FIELDS:
        a = [(_as_bool(x) if f != "status" else x) for x in j[f]]
        b = [(_as_bool(x) if f != "status" else x) for x in j[f + "_look"]]
        if a != b:
            raise SensitivityError(f"{f} differs from the look's")
    conf = j["confirmatory"].astype(bool).to_numpy()
    if [_as_bool(x) for x in j.loc[conf, "rejected"]] != [_as_bool(x) for x in j.loc[conf, "rejected_look"]]:
        raise SensitivityError("a Holm decision differs from the look's")
    # the look's summary: counts, R-6 withdrawals and labels
    n_h, notc = expected_counts(freeze["power_status"])
    if scored.get("n_hypotheses") != n_h or scored.get("not_confirmatory") != notc:
        raise SensitivityError(f"the look's hypothesis counts {scored.get('n_hypotheses')} differ from the freeze's "
                               f"statuses {n_h}")
    want_rm = sorted((r["family"], r["target"], r["arm"]) for r in res["r6_removed"]["roleblock"])
    have_rm = sorted((r["family"], r["target"], r["arm"]) for r in scored.get("r6_labels_removed") or [])
    if want_rm != have_rm:
        raise SensitivityError("R-6 withdrawals differ from the look's")
    want_lab = {f: sorted([t, a] for t, a in v) for f, v in res["labels"]["roleblock"].items()}
    have_lab = {f: sorted([d["target"], d["arm"]] for d in v) for f, v in (scored.get("labels") or {}).items()}
    if want_lab != have_lab:
        raise SensitivityError("labels differ from the look's")
    if registered is not None:          # real look: the registered primary paired rows, too
        reg = {}
        for r in registered:
            reg.setdefault((r.get("split"), r.get("model"), r.get("metric"), r.get("target")), []).append(r)
        for r in mine.itertuples():
            if not _finite(r.diff):
                continue
            g = reg.get((split_of(r.family), r.arm, f"mdsa_diff_vs_{r.comparator}", r.target), [])
            if len(g) != 1:
                raise SensitivityError(f"{len(g)} registered rows for {r.family}/{r.target}/{r.arm}/{r.comparator}")
            got = (g[0]["value"], g[0]["ci_low"], g[0]["ci_high"], (g[0].get("extra") or {}).get("p_value"))
            if not all(_same_num(a, b) for a, b in zip(got, (r.diff, r.ci_low, r.ci_high, r.p_value))):
                raise SensitivityError(f"registered row differs for {r.family}/{r.target}/{r.arm}/{r.comparator}")
    return int(np.isfinite(mine["diff"].to_numpy(float)).sum())


# --------------------------------------------------------------------------------------------- registration plan
_LOG_KEYS = set(inspect.signature(_registry_log_result).parameters)


def _clean(x):
    """JSON-safe ``extra``: numpy scalars to Python, a non-finite float to None (never a number for a skip)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def plan(res: dict, *, common: dict, extra: dict, split_of, n_boot: int) -> LX.Registration:
    """Every row and every declared skip (E1 as corrected): a value or CI that is not finite becomes a skip, never a
    number. Nothing is printed or written here."""
    reg = LX.Registration(common)
    for s in res["skips"]:
        reg.skip(s["kind"], s["cell"], s["reason"])
    ci = (f"paired water-body cluster bootstrap (B={n_boot}, seed {WB_SEED}, percentile; +1-corrected p as R-17a); "
          "sensitivity (amendment §6.2), not the confirmatory statistic")
    note = "post-look water-body sensitivity (O19, O30 F2), from the sealed predictions only; no claim role"
    for r in res["pairs"].to_dict("records"):
        where = f"{split_of(r['family'])} / {r['target']} / {r['arm']} vs {r['comparator']}"
        if not r["evaluable"]:
            continue                                        # declared once per endpoint (endpoint_not_evaluable)
        if not _finite(r["wb_p_value"], r["p_value"]):
            reg.skip("wb_comparison_undefined", where, "a p-value is not finite")
            continue
        reg.add("wb_comparison_undefined", where, model=r["arm"], metric=f"mdsa_diff_vs_{r['comparator']}_wbci",
                value=r["diff"], ci_low=r["wb_ci_low"], ci_high=r["wb_ci_high"], ci_method=ci, target=r["target"],
                split=split_of(r["family"]), n=int(r["n"]), is_baseline=False, notes=f"{note}; status {r['status']}",
                extra=_clean({**extra, "p_value": float(r["wb_p_value"]), "n_waterbodies": int(r["n_waterbodies"]),
                       "wb_seed": WB_SEED, "p_holm": r["wb_p_holm"], "rejected": r["wb_rejected"],
                       "roleblock": {"ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
                                     "p_holm": r["p_holm"], "rejected": r["rejected"], "n_blocks": int(r["n_blocks"]),
                                     "seed": CL.SEED},
                       "family": r["family"], "divisor": int(r["divisor"]), "confirmatory": bool(r["confirmatory"]),
                       "reproduces_look": True}))
    for r in res["endpoints"].to_dict("records"):
        if not r["evaluable"]:
            continue
        where = f"{split_of(r['family'])} / {r['target']} / {r['arm']}"
        for unit in UNITS:
            reg.add("iut_undefined", where, model=r["arm"], metric=f"iut_p_{unit}", value=r[f"p_iu_{unit}"],
                    target=r["target"], split=split_of(r["family"]), n=int(r["n"]), is_baseline=False,
                    notes=f"{note}; intersection-union p over the claim comparators (R-17a)",
                    extra=_clean({**extra, "p_counted": r[f"p_counted_{unit}"], "all_favour": bool(r["all_favour"]),
                           "status": r["status"], "confirmatory": bool(r["confirmatory"])}))
            if r["confirmatory"]:
                lab = r["label"] if unit == "roleblock" else r["label_waterbody"]
                reg.add("label_rule_undefined", where, model=r["arm"], metric=f"label_rule_{unit}",
                        value=1.0 if lab else 0.0, target=r["target"], split=split_of(r["family"]), n=int(r["n"]),
                        is_baseline=False, notes=f"{note}; §6.2 label rule with R-6, under {unit} resampling",
                        extra=_clean({**extra, "family": r["family"]}))
    for r in res["holm"].to_dict("records"):
        where = f"{split_of(r['family'])} / {r['target']} / {r['arm']} / {r['comparator']} ({r['unit']})"
        metric = f"holm_p_{r['unit']}" + ("" if r["comparator"] == "iu" else f"_vs_{r['comparator']}")
        reg.add("holm_undefined", where, model=r["arm"], metric=metric, value=r["p_holm"], target=r["target"],
                split=split_of(r["family"]), n=int(r["n_hypotheses"]), is_baseline=False,
                notes=f"{note}; Holm within {r['family']} with its fixed divisor {r['divisor']}",
                extra=_clean({**extra, "p": r["p"], "rank": int(r["rank"]), "alpha_at_rank": r["alpha_at_rank"],
                       "rejected": bool(r["rejected"]), "divisor": int(r["divisor"]), "form": r["form"]}))
    for r in res["o20"].to_dict("records"):
        where = f"{split_of(r['family'])} / {r['target']} / {r['arm']} members"
        reg.add("per_seed_undefined", where, model=f"{r['arm']}:members", metric="per_seed_rule_o20",
                value=1.0 if r["per_seed_rule_o20"] else 0.0, target=r["target"], split=split_of(r["family"]),
                n=int(r["n_scored"]), is_baseline=False, notes=f"{note}; O20 as extended by O30 F2",
                extra=_clean({**extra, "rule": r["rule"], "n_frozen": int(r["n_frozen"]), "n_scored": int(r["n_scored"]),
                       "k_networks": r["k_networks"], "passed_frozen_code": bool(r["passed_frozen_code"])}))
    return reg


def validate(reg: LX.Registration) -> None:
    """E1 point 4, before anything is shown: every queued row is finite where it carries a number (``Registration``
    queued it so) and holds only ``log_result`` keys; ``common`` too."""
    for r in [reg.common, *reg.rows]:
        bad = set(r) - _LOG_KEYS
        if bad:
            raise SensitivityError(f"registry row with unknown keys {sorted(bad)}")
    for r in reg.rows:
        if not _finite(r["value"]) or any(k in r and r[k] is not None and not _finite(r[k]) for k in LX.VALUE_KEYS):
            raise SensitivityError(f"a queued row is not finite: {r.get('metric')}")
        for k in ("model", "metric", "split"):
            if not r.get(k):
                raise SensitivityError(f"a queued row has no {k}")


# --------------------------------------------------------------------------------------------- preconditions
def _registry(pred) -> list:
    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    out = []
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if pred(r):
                        out.append(r)
    return out


def _ts(r) -> dt.datetime:
    t = dt.datetime.fromisoformat(r["timestamp"])
    if t.tzinfo is None:
        raise SensitivityError(f"registry row {r.get('id')} has a timestamp without a time zone")
    return t


def require_pinned_before_claim(own_sha: str, look_experiment: str, candidate_sha: str) -> dict:
    """O19 / O30 F2: this file's sha256 was registered, against the freeze's candidate, before the claim row."""
    pins = _registry(lambda r: r.get("experiment") == PIN_EXPERIMENT
                     and (r.get("extra") or {}).get("sha256") == own_sha
                     and (r.get("extra") or {}).get("candidate_sha256") == candidate_sha)
    claims = _registry(lambda r: r.get("experiment") == look_experiment and r.get("metric") == "look_claimed")
    if not pins:
        raise SensitivityError(f"O19: sha256 {own_sha[:12]}… of this script is not pinned ({PIN_EXPERIMENT}) against "
                               f"candidate {str(candidate_sha)[:12]}…")
    if len(claims) != 1:
        raise SensitivityError(f"{look_experiment}: {len(claims)} look_claimed rows (expected exactly 1)")
    first = min(pins, key=_ts)
    if not _ts(first) < _ts(claims[0]):
        raise SensitivityError(f"O19: the pin row {first['id']} ({first['timestamp']}) is not before the claim "
                               f"({claims[0]['timestamp']})")
    return {"pin_row": first["id"], "pin_timestamp": first["timestamp"], "claim_row": claims[0]["id"],
            "claim_timestamp": claims[0]["timestamp"]}


def require_registered_look(look_experiment: str, freeze: dict, sums_sha: str, scored: dict) -> list:
    """Real look: claimed, sealed and scored under this freeze, per the registry. Returns its scoring rows."""
    rows = _registry(lambda r: r.get("experiment") == look_experiment)
    by = lambda m: [r for r in rows if r.get("metric") == m]
    claim, sealed, aborted = by("look_claimed"), by("predictions_sealed"), by("look_aborted")
    if len(claim) != 1 or (claim[0].get("extra") or {}).get("freeze_sha256") != freeze["_sha256"]:
        raise SensitivityError(f"{look_experiment}: not claimed exactly once under freeze {freeze['_sha256'][:12]}…")
    if len(sealed) != 1 or (sealed[0].get("extra") or {}).get("freeze_sha256") != freeze["_sha256"] \
            or (sealed[0].get("extra") or {}).get("sha256sums") != sums_sha:
        raise SensitivityError(f"{look_experiment}: the predictions_sealed row is missing, repeated or names another "
                               "seal or freeze")
    if aborted:
        raise SensitivityError(f"{look_experiment}: the look was aborted")
    scoring = [r for r in rows if r.get("metric") not in LK.CONTROL_METRICS]
    if not scoring or len(scoring) != int(scored.get("n_registry_rows") or -1):
        raise SensitivityError(f"{look_experiment}: {len(scoring)} scoring rows, SCORED.json says "
                               f"{scored.get('n_registry_rows')}")
    if any((r.get("config") or {}).get("freeze_sha256") != freeze["_sha256"] for r in scoring):
        raise SensitivityError(f"{look_experiment}: a scoring row was written under another freeze")
    if sum(r.get("metric") == LX.SKIP_METRIC for r in scoring) != 1:
        raise SensitivityError(f"{look_experiment}: not exactly one {LX.SKIP_METRIC} row")
    return scoring


def _excl(p: Path, rec: dict) -> None:
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)


def _inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------------------------- main
def run(*, freeze: dict, n_boot: int, out: Path | None = None, dry_label: str | None = None, register: bool = False,
        log=None, assumed: list | None = None, own_path: Path | None = None) -> dict:
    """The whole post-look computation. ``dry_label`` set: the development dry run under
    ``test_looks_dryrun/<label>`` (never registers). Otherwise the real look, which registers with ``log``."""
    dry = dry_label is not None
    if dry == register:
        raise SensitivityError("a dry run never registers; a real run always does")
    if dry and not LABEL_RE.match(dry_label):
        raise SensitivityError(f"dry-run label {dry_label!r} is not a plain folder name")
    LS = look_module()
    root = f"{LK.DRYRUN_ROOT}/{dry_label}" if dry else LK.ROOT
    cell = (LS.DRY_CELLS if dry else LS.REAL_CELLS)["lake"]
    look_dir = LK.look_dir(LOOK, root)
    own_sha = sha256_file(own_path or Path(__file__))
    look_exp = LK.experiment(LOOK, freeze["data_version"])
    experiment = f"{look_exp}_wbsens"
    default_out = look_dir / OUT_NAME
    out = Path(out) if out is not None else default_out
    if not dry and out.resolve() != default_out.resolve():
        raise SensitivityError(f"a real run writes to {default_out} only")
    if dry and not _inside(out, default_out) and (_inside(out, paths.REPO_ROOT) or _inside(out, paths.RUNS_ROOT)):
        raise SensitivityError(f"a dry run writes to {default_out} or to a scratch folder outside the repository and "
                               "the runs root")
    # ---- the look: claimed, sealed, scored under this freeze
    for need in ("TEST_LOOK.json", "PREDICTIONS_SAVED.json", "SCORED.json", "scores/endpoints.csv"):
        if not (look_dir / need).is_file():
            raise SensitivityError(f"{LOOK}: {need} is missing — the look is not claimed, sealed and scored")
    if (look_dir / "ABORTED.json").exists():
        raise SensitivityError(f"{LOOK}: the look was aborted")
    claimed, scored = (json.loads((look_dir / f).read_text()) for f in ("TEST_LOOK.json", "SCORED.json"))
    if claimed.get("look") != LOOK or claimed.get("experiment") != look_exp \
            or claimed.get("freeze_sha256") != freeze["_sha256"]:
        raise SensitivityError(f"{LOOK}: claimed under another freeze or experiment than {str(freeze['_sha256'])[:20]}")
    if scored.get("look") != LOOK or scored.get("primary_cell") != freeze["test_s_primary_cell"]:
        raise SensitivityError(f"{LOOK}: scored with another primary cell than the freeze's")
    if dry and (scored.get("dry_run") != dry_label or list(scored.get("assumed") or []) != list(assumed or [])):
        raise SensitivityError(f"the dry run was scored as {scored.get('dry_run')!r} with assumptions "
                               f"{scored.get('assumed')}, not {dry_label!r} with {assumed}")
    if not dry and ("dry_run" in scored or int(scored.get("n_boot", -1)) != CL.N_BOOT or n_boot != CL.N_BOOT):
        raise SensitivityError(f"a real look is scored and re-run with B = {CL.N_BOOT}")
    required = LK.sealed_columns(freeze["sealed_models"])
    pred_dir, sums_sha, listed = verify_seal(look_dir, required)
    pre = {"script_sha256": own_sha, "sealed_sha256sums": sums_sha, "look_dir": str(look_dir),
           "freeze_sha256": freeze["_sha256"]}
    registered, lock = None, None
    split_of = lambda fam: f"{LOOK} {cell} (primary: {freeze['test_s_primary_cell']}; {fam})"
    if not dry:
        scoring = require_registered_look(look_exp, freeze, sums_sha, scored)
        pre.update(require_pinned_before_claim(own_sha, look_exp, freeze.get("candidate_sha256")))
        if LK.registry_rows(experiment) or (look_dir / MARKER).exists() or out.exists():
            raise SensitivityError(f"{LOOK}: the sensitivity already ran ({experiment}) — it runs once")
        registered = [r for r in scoring if str(r.get("metric", "")).startswith("mdsa_diff_vs_")
                      and "(primary: " in str(r.get("split", ""))]
        lock = look_dir / LOCK
        try:
            _excl(lock, {"pid": os.getpid(), "started": dt.datetime.now().isoformat(timespec="seconds"),
                         "script_sha256": own_sha})
        except FileExistsError as e:
            raise SensitivityError(f"{lock} exists — a run holds the look or crashed (inspect it; it is never taken "
                                   "over)") from e
    # ---- computation (nothing shown yet)
    lake = read_sealed_table(pred_dir, f"cell_{cell}.parquet", listed)
    res = analyse(lake, freeze, n_boot=n_boot)
    n_rep = check_reproduction(res, pd.read_csv(look_dir / "scores" / "endpoints.csv", float_precision="round_trip"),
                               scored, freeze, registered, split_of)
    extra = {"look": LOOK, **pre, "n_reproduced_pairs": n_rep, "n_boot": int(n_boot), "wb_seed": WB_SEED,
             "roleblock_seed": CL.SEED, "ruling": RULING, "primary_cell": freeze["test_s_primary_cell"]}
    common = {"workstream": LK.WORKSTREAM, "experiment": experiment,
              "data_manifests": [f"orbit_{freeze['data_version']}"], "artifacts": [str(out)],
              "config": {"freeze_sha256": freeze["_sha256"], "script_sha256": own_sha, "n_boot": int(n_boot),
                         "wb_seed": WB_SEED}}
    reg = plan(res, common=common, extra=extra, split_of=split_of, n_boot=n_boot)
    validate(reg)                                  # E1: refused here, before anything is shown
    # ---- outputs (after validation)
    out.mkdir(parents=True, exist_ok=False)
    res["pairs"].to_csv(out / "pairs.csv", index=False)
    res["endpoints"].to_csv(out / "endpoints.csv", index=False)
    res["holm"].to_csv(out / "holm.csv", index=False)
    res["o20"].to_csv(out / "o20.csv", index=False)
    summary = {"experiment": experiment if not dry else f"{experiment} (dry run, not registered)",
               "dry_run": dry_label, "n_boot": int(n_boot), "wb_seed": WB_SEED, "n_reproduced_pairs": n_rep,
               "n_planned_rows": len(reg.rows), "skips": reg.skips,
               "labels": {u: {f: [list(x) for x in v] for f, v in res["labels"][u].items()} for u in UNITS},
               "r6_removed": res["r6_removed"], "assumed": assumed or [], **pre}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    pd.set_option("display.width", 250)
    p = res["pairs"]
    if len(p):
        print(p[["family", "target", "arm", "comparator", "status", "n", "diff", "ci_low", "ci_high", "p_value",
                 "n_blocks", "wb_ci_low", "wb_ci_high", "wb_p_value", "n_waterbodies"]].round(4).to_string(index=False))
    print(res["endpoints"][["family", "target", "arm", "status", "p_iu_roleblock", "p_iu_waterbody", "all_favour",
                            "per_seed_passed", "label", "label_waterbody"]].round(4).to_string(index=False))
    if len(res["holm"]):
        print(res["holm"][["family", "divisor", "unit", "target", "arm", "comparator", "p", "p_holm",
                           "rejected"]].round(4).to_string(index=False))
    print(res["o20"][["family", "target", "arm", "n_frozen", "n_scored", "k_networks", "passed_frozen_code",
                      "per_seed_rule_o20"]].to_string(index=False))
    print(f"reproduction check: PASSED ({n_rep} role-block pairs equal the look's within {TOL:g}); declared skips: "
          f"{len(reg.skips)}; planned rows: {len(reg.rows)}")
    n_written = 0
    if register:
        n_written = reg.write(log, model=SCRIPT_MODEL, split=f"{LOOK} water-body sensitivity (O19)")
        _excl(look_dir / MARKER, {"experiment": experiment, "n_rows": n_written, **pre,
                                  "finished": dt.datetime.now().isoformat(timespec="seconds")})
        lock.unlink()
    return {"experiment": summary["experiment"], "n_planned": len(reg.rows), "n_written": n_written,
            "n_skips": len(reg.skips), "n_reproduced_pairs": n_rep, "out": str(out), **pre}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run-label", default=None, help="development: a sealed dry run under test_looks_dryrun/")
    ap.add_argument("--candidate", default=None, help="dry run only: the candidate file the dry run was made from")
    ap.add_argument("--n-boot", type=int, default=CL.N_BOOT, help=f"dry run only; a real look uses {CL.N_BOOT}")
    ap.add_argument("--out", default=None, help="dry run only: a scratch output folder")
    a = ap.parse_args(argv)
    if a.dry_run_label:
        from sentinel.models.orbit_v2 import devm as DM

        LS = look_module()
        freeze, assumed = LS.dry_freeze(Path(a.candidate or LK.CANDIDATE_FILE), a.dry_run_label, DM.VERSION)
        res = run(freeze=freeze, n_boot=a.n_boot, out=Path(a.out) if a.out else None, dry_label=a.dry_run_label,
                  register=False, assumed=assumed)
    else:
        if a.n_boot != CL.N_BOOT or a.out or a.candidate:
            raise SystemExit(f"a real look uses B = {CL.N_BOOT}, the FREEZE and writes beside the look")
        from sentinel.core.registry import log_result

        freeze = LK.load_freeze()              # ONLY FREEZE_orbit_S.json, as the look itself
        res = run(freeze=freeze, n_boot=CL.N_BOOT, register=True, log=log_result)
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
