# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The H-GEO family inside the NEON single look ``M3/test``.

Authority: amendment ``microbe_arch_v2_amendment.md`` §7.4 and §7.7 ("GEO is scored in the same look ``M3/test`` as
H-M3; primary and GEO predictions are sealed together"); lead rulings I-03, I-05, OQ4 and B11; round-3 rulings
(the GEO extension is a NEW file, and ``scripts/eval/microbe_final.py`` only calls it). This module is under
``sentinel/models/microbe/``, so the NEON guard's scoring-code hash covers it.

**Prediction** (:func:`predict`, called inside the open claim, before sealing). For each held-out NEON domain g, on
the ``timeout`` route (the H-GEO block is the 2024 holdout only; §7.4: the reserve is descriptive for GEO):
- every model was fitted BEFORE the claim on the development events outside g (deviations 01, option 2;
  ``scripts/eval/microbe_prefit.py``); the claim only loads each pinned state, checks its sha256 and predicts the
  holdout events in g;
- the models are M\\*_GEO and its per-target references: ``tier0_best`` (its per-target member, from the pinned
  family-G choice file) and the stronger of RF/XGB[genus-CLR], tuned or untuned, as frozen;
- the protected label file is **not** opened at this stage;
- stochastic models: seeds 0–2, each seed saved, with the seed mean as the scored prediction.

**Scoring-window labels** (:func:`scoring_labels`). ``microbe_geo.load_protected_labels`` requires an *unsealed*
claim (``testlook.require_open_claim``), so it cannot serve scoring. This function reads the protected GEO labels only
when all of the following hold:
- the look is sealed and ``check_sealed`` passes;
- it is not scored and not aborted;
- no scoring row of the look exists;
- the claim record names this host and this freeze's sha256.

That is the rule of ``testlook_ea.label_file``. The pid is not required, so that ``--rescore-from-saved`` stays
possible: after sealing, a label can no longer influence a prediction. It is called once, before the first scoring
row of the look is logged.

**Scoring** (:func:`score`). Per GEO target: pooled R² of M\\*_GEO with cluster CIs, and the paired R² difference
against each reference with the site-cluster **and** the domain-cluster bootstrap (B = 2,000). Holm runs across the 8
targets, per reference role (``tier0`` and ``genus``) and per unit. A target counts only if every comparison is
Holm-significant on both units with a positive difference. H-GEO passes on ≥ 2 targets. The underpowered flags of the
pinned power file are carried on each row.

**Further steps of the same pass.**
- The strongest-simple-baseline comparison (deviations 02 and 06) and the per-seed rule B4 also run here, and they
  decide ``label_eligible``.
- The registered sensitivity analysis without time-matched chemistry (``chem_match == 'time'``; amendment §7.3,
  protocol §2.2) is computed here too, as descriptive rows. The labels are never re-read (I-05 review I5-1).
- Every row carries the rev1 N-3 label text (``testlook.LABEL_TEXT``; I5-4).
- **All or nothing** (I-05 re-review R-1). Every GEO result, the sensitivity included, is computed and every row is
  checked (finite value, serialisable) before the first GEO row is logged; the rows are then written together
  (``testlook.log_family``). A fault in the confirmatory part leaves no GEO row, and the driver records the family
  as not scored. No NaN row is ever logged: a target without a finite R² is listed on the decision row.
- **The sensitivity never stops the family** (R-1 item 3). It is descriptive: if it fails, or a target has too few
  rows outside the time-matched chemistry, the decision row (``hgeo_targets_passing``) records it and the family
  completes.
- **The reserve route is descriptive for GEO** (amendment §7.4) and is not predicted. The summary row records this.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.models.microbe import testlook as TL

PREFIX = "timeout__geo__"
N_BOOT = 2000
N_JOBS = 6
POWER_FILE = paths.REPO_ROOT / "docs" / "preregistration" / "microbe_geo_power.json"
NOT_RUN = "geo_not_run.json"
IDS = "geo_test_ids.json"
ROLE_TIER0 = "tier0"
ROLE_GENUS = "genus"


def tier0_choice_path(track: str) -> Path:
    return paths.RUNS_ROOT / "microbe" / "cv_archv2" / track / "G" / "tier0_best_choice.json"


def tier0_choice(track: str) -> dict:
    return json.loads(tier0_choice_path(track).read_text())


def refs_by_target(mg: dict, choice: dict) -> dict:
    """{target: {role: concrete model name}}. ``tier0_best`` resolves to its per-target member."""
    from sentinel.data.microbe_geo import GEO_TARGETS

    out = {}
    for t in GEO_TARGETS:
        roles = {}
        for ref in mg["pass_refs"][t]:
            if ref == "tier0_best":
                roles[ROLE_TIER0] = choice[t]["model"]
            else:
                roles[ROLE_GENUS] = ref
        if set(roles) != {ROLE_TIER0, ROLE_GENUS}:
            raise ValueError(f"H-GEO needs one tier-0 and one genus reference per target; {t}: {mg['pass_refs'][t]}")
        out[t] = roles
    return out


def model_names(mg: dict, choice: dict) -> list[str]:
    names = [mg["name"]]
    for roles in refs_by_target(mg, choice).values():
        names += [n for n in roles.values() if n not in names]
    return names


def _dev_mask(S: pd.DataFrame, track: str) -> np.ndarray:
    src = S["source_product"].astype(str)
    date = pd.to_datetime(S["collect_date"])
    dev = (src == "DP1.20141.002") & (date < pd.Timestamp("2024-01-01"))
    if track == "lodo_x001":
        dev = dev | ((src == "DP1.20141.001") & (date >= pd.Timestamp("2017-01-01")))
    return dev.to_numpy()


def predict(fr: dict, look: str, design, folds, out: Path) -> list[str]:
    """Writes ``timeout__geo__<model>[__seed<s>].parquet`` and ``geo_test_ids.json`` into the predictions folder.
    Returns the model names."""
    from sentinel.data.microbe_geo import GEO_TARGETS
    from sentinel.models.microbe import prefit as PF

    mg = fr["model_geo"]
    choice = tier0_choice(mg["track"])
    names = model_names(mg, choice)
    from sentinel.models.microbe import prefit_look as PLK

    mans = PLK.load_parts(fr, PLK.G_PARTS)   # review R5: the G manifest is read here only, inside the GEO try
    from sentinel.models.microbe import seed_rule as SR

    seeds: dict = {}
    for nm in names:                     # every seed sealed beside the mean (ruling B4); ensembles included (F8)
        mean, frames = SR.predict_pinned_seeds(fr, "G", "timeout", nm, design, folds, mans)
        for s, p in frames.items():
            p[list(GEO_TARGETS)].to_parquet(out / f"{PREFIX}{nm}__seed{s}.parquet")
        mean[list(GEO_TARGETS)].to_parquet(out / f"{PREFIX}{nm}.parquet")
        seeds[nm] = sorted(frames)
    # deviations 02 and 06: each GEO target's strongest simple baseline, from its pinned states (G manifests only)
    xmans = {k[len(PLK.EXTRA):]: v for k, v in PLK.load_extra_parts(
        fr, [q for q in PLK.required_extra_parts(fr) if q.startswith("G:")]).items()}
    bm, bs, bseeds = SR.predict_baselines(fr, "G", "timeout", design, folds, mans, xmans)
    bm.to_parquet(out / f"{PREFIX}ssb.parquet")
    for s, f in bs.items():
        f.to_parquet(out / f"{PREFIX}ssb__seed{s}.parquet")
    ids = sorted(map(str, np.concatenate([np.asarray(f.test) for f in folds])))
    (out / IDS).write_text(json.dumps({"timeout": ids, "models": names, "track": mg["track"], "seeds": seeds,
                                       "ssb_seeds": bseeds}))
    return names


def scoring_labels(look: str, fr: dict) -> pd.DataFrame:
    """Protected GEO labels of the sealed test ids, only inside the scoring window (see the module docstring)."""
    from sentinel.data import microbe_geo as G

    d = TL.check_sealed(look)                    # sealed, not scored, SHA256SUMS and the sealed row verified
    TL.assert_no_scoring_rows(look)
    st = TL._state(look)
    if st["aborted"]:
        raise TL.ProtectedDataError(f"{look}: aborted — no GEO label is read")
    rec = json.loads((TL.look_dir(look) / "TEST_LOOK.json").read_text())
    if rec.get("host") != socket.gethostname():
        raise TL.ProtectedDataError(f"{look}: the claim was made on another host")
    want = fr.get("_sha256")
    if not want or rec.get("freeze_sha256") != want:
        raise TL.ProtectedDataError(f"{look}: the claim was made under another freeze")
    if (d / NOT_RUN).exists():
        raise TL.ProtectedDataError(f"{look}: the GEO family was not run; no GEO label is read")
    ids = json.loads((d / IDS).read_text())["timeout"]
    f = G.dataset_dir() / "protected_labels.parquet"
    tab = pd.read_parquet(f).set_index("sample_id")
    keep = pd.Index(ids).intersection(tab.index)
    return tab.loc[keep, list(G.GEO_TARGETS)]


def underpowered() -> dict:
    if not POWER_FILE.is_file():
        return {}
    pw = json.loads(POWER_FILE.read_text())          # written once by scripts/eval/microbe_geo_power.py
    return {t: bool(v.get("underpowered")) for t, v in (pw.get("power") or {}).items() if isinstance(v, dict)}


def score(fr: dict, look: str, d: Path, labels: pd.DataFrame) -> dict:
    """H-GEO rows, logged after the H-M3 rows of the same look. Every result is computed before the first row is
    logged (I-05 re-review R-1)."""
    from sentinel.data.microbe_geo import GEO_TARGETS
    from sentinel.eval.bootstrap import holm_bonferroni
    from sentinel.models.microbe import evaluate as E

    mg = fr["model_geo"]
    choice = tier0_choice(mg["track"])
    refs = refs_by_target(mg, choice)
    names = model_names(mg, choice)
    P = {nm: pd.read_parquet(d / f"{PREFIX}{nm}.parquet") for nm in names}
    S = pd.read_parquet(paths.PROCESSED / "microbe_wq" / "samples.parquet").set_index("sample_id", drop=False)
    idx = P[mg["name"]].index
    Sx = S.loc[idx]
    dom, site = Sx["domain_id"].astype(str), Sx["site_id"].astype(str)
    lab = labels.reindex(idx)
    flags = underpowered()
    res, pv = {}, {u: {} for u in ("site", "domain")}
    for t in GEO_TARGETS:
        y = lab[t].to_numpy(float)
        if np.isfinite(y).sum() < 10:
            continue
        pm = P[mg["name"]][t].to_numpy(float)
        sm = E.summary(y, pm, dom.to_numpy())
        ci = E.cis(y, pm, dom.to_numpy(), site.to_numpy(), n_boot=N_BOOT)
        rec = {"r2": sm["r2"], "ci": ci["r2"], "n": sm["n"], "vs": {}}
        for role, ref in refs[t].items():
            a = E.paired_vs(y, P[mg["name"]][t], P[ref][t], dom, site, n_boot=N_BOOT)
            b = E.paired_vs(y, P[mg["name"]][t], P[ref][t], dom, dom, n_boot=N_BOOT)
            rec["vs"][role] = {"ref": ref, "diff": a["diff"], "ci_site": [a["ci_low"], a["ci_high"]],
                               "p_site": a["p_value"], "ci_domain": [b["ci_low"], b["ci_high"]], "p_domain": b["p_value"]}
            pv["site"][(t, role)] = a["p_value"]
            pv["domain"][(t, role)] = b["p_value"]
        res[t] = rec
    holm_filled = {}
    for role in (ROLE_TIER0, ROLE_GENUS):           # Holm across the 8 targets, per reference role and unit
        rej = {}
        for u in ("site", "domain"):                 # pre-freeze review G-1: m FIXED at 8; a target with too few
            fam = {t: 1.0 for t in GEO_TARGETS}      # labels or a NaN p stays in as not rejected, and is recorded
            fam.update({k[0]: float(v) for k, v in pv[u].items() if k[1] == role and np.isfinite(v)})
            holm_filled[f"{role}|{u}"] = sorted(t for t in GEO_TARGETS if not (
                (t, role) in pv[u] and np.isfinite(pv[u][(t, role)])))
            rej[u] = holm_bonferroni(fam)
        for t, rec in res.items():
            if role in rec["vs"]:
                rec["vs"][role]["holm_both"] = bool(rej["site"].get(t) and rej["domain"].get(t)
                                                    and rec["vs"][role]["diff"] > 0)
    passed = {t: bool(rec["vs"]) and all(v.get("holm_both") for v in rec["vs"].values()) for t, rec in res.items()}
    # deviations 02/06: M*_GEO against each target's strongest simple baseline (Holm across the targets, both units)
    from sentinel.models.microbe import prefit_extra as PX
    from sentinel.models.microbe import seed_rule as SR

    Bg = pd.read_parquet(d / f"{PREFIX}ssb.parquet") if (d / f"{PREFIX}ssb.parquet").is_file() else pd.DataFrame()
    recs = {t: (lab[t].to_numpy(float), P[mg["name"]][t], Bg[t].reindex(idx), dom, site) for t in res
            if t in Bg.columns and t not in SR.DESCRIPTIVE}
    ssb = PX.ssb_compare(recs, N_BOOT)
    # ruling B4: every candidate seed against every seed of every comparator (both roles and the baseline)

    meta = json.loads((d / IDS).read_text()) if (d / IDS).is_file() else {}
    sd, bsd = meta.get("seeds") or {}, meta.get("ssb_seeds") or {}

    def sf(nm, s):
        return pd.read_parquet(d / f"{PREFIX}{nm}__seed{s}.parquet")

    hyps = {}
    if mg["name"] in sd:
        cfr = {s: sf(mg["name"], s) for s in sd[mg["name"]]}
        for t, rec in res.items():
            # NEON delta review B-1: keyed by ROLE (tier-0, genus), as the seed-mean H-GEO test is, so each B4 Holm
            # family holds every GEO target of its role, whichever model fills the role for a target
            refs = {role: {s: sf(v["ref"], s)[t] for s in sd.get(v["ref"], [])} for role, v in rec["vs"].items()}
            if bsd.get(t) and t not in SR.DESCRIPTIVE:
                refs["strongest_simple_baseline"] = {s: sf("ssb", s)[t].reindex(idx) for s in bsd[t]}
            hyps[t] = (lab[t].to_numpy(float), dom, site, {s: f[t] for s, f in cfr.items()}, refs)
    b4 = SR.b4_check(hyps, N_BOOT, family_keys=list(GEO_TARGETS))           # G-1: m fixed at 8
    for t, rec in res.items():
        rec["vs_ssb"] = ssb.get(t) or {"status": "no baseline prediction"}
        rec["b4"] = b4.get(t) or {"pass": False, "status": "no per-seed predictions"}
        rec["label_eligible"] = bool(passed[t] and (ssb.get(t) or {}).get("holm_both") and rec["b4"]["pass"])
    # I-05 re-review R-1: every GEO result is computed and every row checked before the first GEO row is logged; the
    # rows are then written together (``TL.log_family``), so a late fault leaves no partial family.
    n_pass = int(sum(passed.values()))
    base = {"workstream": TL.WORKSTREAM, "experiment": look, "model": mg["name"],
            "data_manifests": ["microbe_wq", "microbe_wq_geo"]}
    rows, not_logged = [], {}
    for t, rec in res.items():
        if not TL.finite(rec["r2"]):                 # never a NaN row: the target's status goes on the decision row
            not_logged[t] = f"R² not finite ({rec['r2']!r})"
            continue
        rows.append(dict(base, metric="r2", value=rec["r2"], target=t, ci_low=rec["ci"]["ci_low"],
                         ci_high=rec["ci"]["ci_high"], ci_method="cluster bootstrap B=2000, unit=site",
                         split="M3/test/geo", n=rec["n"],
                         extra={"family": "H-GEO", "vs": rec["vs"], "passes_all_refs": passed[t],
                                "n_hypotheses": len(GEO_TARGETS), "underpowered": flags.get(t),
                                "vs_strongest_simple_baseline": rec["vs_ssb"], "b4_seeds": rec["b4"],
                                "label_eligible": rec["label_eligible"], "freeze_sha256": fr["_sha256"],
                                "label_text": TL.LABEL_TEXT}))

    # amendment §7.3 / protocol §2.2 (I-05 review I5-1): the sensitivity without time-matched chemistry. It is
    # DESCRIPTIVE, so it never stops the family (R-1 item 3): a failure, and each target without an estimate, are
    # recorded on the decision row instead.
    def _sens():
        roles = refs_by_target(mg, choice)           # ``refs`` was re-bound by the B4 step above
        return SR.time_match_sensitivity(S, P, mg["name"], {t: list(roles[t].values()) for t in res}, list(res),
                                         labels=lab)

    sens, sens_rows, not_est, sens_failed = TL.descriptive_sensitivity(
        _sens, lambda sn: TL.sensitivity_rows(sn, base, "M3/test/geo/sens_no_time_match", {
            "family": "H-GEO", "freeze_sha256": fr["_sha256"],
            "rule": "amendment §7.3; protocol §2.2 sensitivity (chem_match != 'time')"}))
    rows += sens_rows
    rows.append(dict(base, metric="hgeo_targets_passing", value=float(n_pass), split="M3/test/geo",
                     extra={"family": "H-GEO", "pass": n_pass >= 2, "passed": passed, "freeze_sha256": fr["_sha256"],
                            "label_eligible": sorted(t for t, rec in res.items() if rec["label_eligible"]),
                            "label_text": TL.LABEL_TEXT, "targets_not_logged": not_logged,
                            "holm": {"grouping": "reference role (B-1)", "m": len(GEO_TARGETS),
                                     "filled_as_not_rejected": holm_filled,
                                     "targets_not_scored": sorted(set(GEO_TARGETS) - set(res))},  # G-1: all 8 reported
                            "sensitivity_not_estimable": not_est, "sensitivity_failed": sens_failed,
                            "reserve_route": "descriptive by amendment §7.4; GEO is not predicted on the reserve route"}))
    TL.log_family(rows)
    return {"status": "scored", "hgeo_targets_passing": n_pass, "hgeo_pass": n_pass >= 2,
            "sensitivity_no_time_match": sens, "sensitivity_not_estimable": not_est, "sensitivity_failed": sens_failed,
            "targets_not_logged": not_logged, "label_text": TL.LABEL_TEXT,
            "reserve_route": "descriptive (amendment §7.4); not predicted"}


def record_not_scored(look: str, reason: str) -> None:
    """The GEO family is reported as not scored; the primary look is unaffected."""
    TL._log(look, "geo_family_not_scored", 1.0, error=reason[-1000:])
