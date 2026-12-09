#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write the M3 NEON freeze CANDIDATE for the look ``M3/test`` after architecture round v2
(``docs/preregistration/FREEZE_microbe_candidate.json``; ``status: CANDIDATE`` + ``NOT_A_FREEZE``; the guard
``sentinel.models.microbe.testlook.load_freeze`` refuses it). The lead reviews it and writes ``FREEZE_microbe.json``.

Authority: lead rulings of 2026-12-07 (``docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`` §B M3 NOW: "Write the
NEON freeze candidate now, with the not-run list. No new arm joins the NEON look"); amendment
``microbe_arch_v2_amendment.md`` §11 as ruled in ``microbe_arch_v2_lead_rulings.md`` (A3, B3, B8, B12, OQ4, OQ12).

What it does (read-only except the one output file; no registry row; no protected or holdout row is read):

* **Selection (amendment §11.1, protocol §6).** M\\* is the highest mean pooled development-LODO R² over the 8
  primary targets among the *declared DNA-encoded candidates* (``CANDIDATES_P``), each on its track, read from the
  registry rows (superseded rows dropped; the row ids used are written into the candidate). ``xgb_v4mr`` is not
  eligible (ruling B12). Ties within 0.005 go to the simpler model (``SIMPLICITY``).
  M\\*_GEO is selected the same way over the GEO entries G1, G3, G7, G8, G9 (G2, G4, G6 dropped by ruling A3; G5 and
  G10 not run).
* **References.** Per primary target: the tier-0 choice, the stronger of RF[genus-CLR] tuned/untuned, the stronger
  of XGB[genus-CLR] tuned/untuned (protocol §1, W6), the baseline fusion ``ens_ridge_clr+xgb_clr`` when M\\* is a
  fusion (protocol §10.3; round-3 brief X8), and the stronger +context genus baseline when M\\* reads context
  (§10.4). Per GEO target (H-GEO, amendment §7.4): ``tier0_best`` and the stronger of RF/XGB[genus-CLR],
  tuned or untuned. Per target and family, the **strongest simple baseline** (amendment §6: the best development
  model of the parity list that is not the candidate) is pinned for any SOTA wording.
* **Not-run list and pending list.** Every arm not run, with the reason and the record that shows it. Every item
  that must close before the lead can write the freeze is listed under ``pending``; the candidate is regenerated
  (never edited) when they close.

    PYTHONPATH=. python -B scripts/eval/microbe_freeze_candidate_v2.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))   # microbe_code_pin (review R2: the candidate names the code-pin row)

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.microbe import testlook as TL  # noqa: E402

PRIMARY = ("log_tn", "log_tp", "log_doc", "log_no3", "log_sc", "log_turb", "do", "log_chla")
GEO = ("ph", "log_cl", "log_so4", "log_ca", "log_dic", "do_sat", "log_nh4", "log_uv254")
SPLITS = {"lodo": "neon_dev/lodo_cv", "lodo_x001": "neon_dev/lodo_x001_cv"}

# Declared DNA-encoded SENTINEL candidates for H-M3 (no taxonomy labels), with the text that declared each.
CANDIDATES_P = {
    "seqset_dnabert": "protocol §6", "seqset_kmer": "protocol §6", "seqset_id": "protocol §6",
    "ridge_seqemb": "protocol §6", "rf_seqemb": "protocol §6",
    "ridge_seqclust": "protocol §10.2 (cycle 2)", "ridge_seqclust_kmer": "protocol §10.2 (cycle 2)",
    "ridge_seqclust_multi": "protocol §10.2 (cycle 2)",
    "ridge_v4clr": "protocol §10.3 (cycle 3)", "xgb_v4clr": "protocol §10.3 (cycle 3)",
    "ens_ridge_v4clr+xgb_v4clr": "protocol §10.3 (cycle-3 fusion analogue)",
    "xgb_v4clr_context": "protocol §10.4 (+context bar)",
    "ens_ridge_v4clr+xgb_v4clr+context_ridge": "protocol §10.4 (+context bar)",
    "seqset_kmer_v4": "protocol §10.6/§10.8 #1-#2", "seqset_kmer_v4_150": "protocol §10.8 #3",
    "seqset_kmer_v4_150_emp": "protocol §10.8 #4", "niche_s": "amendment §2, slot #6 (+context bar, ruling B12)",
}
NOT_ELIGIBLE_P = {"xgb_v4mr": "ruling B12: taxonomy labels; not eligible as M* for H-M3"}
GEO_ENTRIES = {"G1": "niche_s", "G3": "xgb_v4mr", "G7": "xgb_v4clr", "G8": "xgb_v4clr_context",
               "G9": "ens_ridge_v4clr+xgb_v4clr"}
# amendment §11.1 simplicity order for ties (lower is simpler); unlisted models rank after the listed tables
SIMPLICITY = {"ridge": 0, "tree": 1, "xgb_v4mr": 2, "xgb_v4mr_stack": 3, "niche_s": 4, "neural": 5}
# amendment §6 parity list (comparators) per family; the strongest simple baseline is the best of these. No TabPFN
# entry (tabpfn_clr, tabpfn_v4clr): no TabPFN anywhere, and its baselines are replaced by the strongest non-TabPFN
# ones (ruling NO_TABPFN rev1 N-2, row 646092e919b2; deviations 06, stamped by row 591811d53920)
PARITY = ("tier0_best", "global_mean", "context_ridge", "context_rf", "rf_clr", "xgb_clr", "rf_clr_tuned", "xgb_clr_tuned", "ridge_clr",
          "ens_ridge_clr+xgb_clr", "rf_clr_context", "xgb_clr_context", "xgb_v4clr", "xgb_v4clr_context",
          "ridge_v4clr", "ens_ridge_v4clr+xgb_v4clr", "rf_v4clr", "xgb_v4clr_3000", "xgb_gfo",
          "wa_tol", "wa_pls", "xgb_v4clr_mo", "xgb_clr_stack")

GOVERNING = (
    "docs/preregistration/microbe_protocol.md", "docs/preregistration/microbe_ea_protocol.md",
    "docs/preregistration/events_microbe_protocol.md", "docs/preregistration/microbe_split.json",
    "docs/preregistration/microbe_split_lodo_x001.json", "docs/preregistration/microbe_arch_v2_amendment.md",
    "docs/preregistration/microbe_arch_v2_lead_rulings.md",
    "docs/preregistration/microbe_arch_v2_v4mr_lead_ruling_20261110.md",
    "docs/preregistration/microbe_arch_v2_deviations_01.md", "docs/preregistration/microbe_arch_v2_dev01_lead_rulings.md",
    "docs/preregistration/microbe_arch_v2_deviations_02.md",
    "docs/preregistration/microbe_arch_v2_deviations_02_lead_rulings.md",
    "docs/preregistration/microbe_arch_v2_deviations_03.md",
    "docs/preregistration/microbe_arch_v2_deviations_03_lead_rulings.md",
    "docs/preregistration/microbe_arch_v2_log.md", "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md",
    "sentinel/data/microbe_geo.py",
    # review of 2026-12-07, R7 (I-05: every stamped deviations file): the round-3 files
    "docs/preregistration/microbe_round3_amendment.md", "docs/preregistration/microbe_round3_lead_rulings.md",
    "docs/preregistration/microbe_round3_route.md", "docs/preregistration/microbe_round3_deviations_01.md",
    "docs/preregistration/microbe_round3_deviations_02.md",
    # no TabPFN (ruling rev1) and its replacement baselines (deviations 06 and its lead rulings D6-1..D6-4)
    "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md", "docs/preregistration/microbe_round3_deviations_06.md",
    "docs/preregistration/microbe_round3_deviations_06_lead_rulings.md",
    # I-05 review I5-6: every stamped round-3 deviations file and the original no-TabPFN ruling (whose rule rev1 keeps)
    "docs/preregistration/microbe_round3_deviations_03.md", "docs/preregistration/microbe_round3_deviations_03_lead_rulings.md",
    "docs/preregistration/microbe_round3_deviations_04.md", "docs/preregistration/microbe_round3_deviations_04_lead_rulings.md",
    "docs/preregistration/microbe_round3_deviations_05.md", "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md",
)

NOT_RUN = [
    {"arm": "D2 NicheGeo-Phys (slot #8 if the D1 gate passed)", "reason": "D1 gate failed on both conditions",
     "record": "registry f24d408cb4fe (supersedes 0dd1bce4203f); log E32"},
    {"arm": "D3b xgb_v4mr_stack (slot #8)", "reason": "projected 98-107 CPU-h (family P) against 12 stamped; no "
     "reduction remains the pre-registered arm", "record": "log E31-E33 (lead decision of 2026-11-13)"},
    {"arm": "G5 (slot-#8 model on GEO)", "reason": "slot #8 not run", "record": "log E33, E39"},
    {"arm": "G2, G4, G6 (lodo_x001 GEO entries)", "reason": "dropped by ruling A3 (cap of 8)",
     "record": "microbe_arch_v2_lead_rulings.md A3"},
    {"arm": "G10 (+QMP twin of the best GEO entry) and the D4 +QMP twins", "reason": "not chosen before the stamped "
     "date; arms unfinished on 2026-11-30 are not run (OQ12); no new arm joins the NEON look (lead 2026-12-07)",
     "record": "LEAD_RULINGS_ROUND3_20261207 §B M3; confound rows aebe3c13e662..01ea6ca3de74"},
    {"arm": "niche_s_qmp", "reason": "only if G10 named G1; G10 not run", "record": "amendment §5; log E39-E40"},
    {"arm": "H4 England-internal", "reason": "label file has no site or date key", "record": "dev02 lead rulings §2"},
    {"arm": "GAS-3 dissolved gases", "reason": "download not authorised (L5); Test-B only (B11)",
     "record": "microbe_arch_v2_lead_rulings.md L5, B11"},
    {"arm": "cycle-6 #5 (EMP-pretrained SeqSet on lodo_x001); MiCoDa fetch", "reason": "#4 below #3 (rule)",
     "record": "protocol §10.8; amendment §1.1"},
    {"arm": "the V4-window DNA-LM reserve slot", "reason": "dropped by the stamp", "record": "amendment §1.2"},
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def registry_table() -> dict:
    """{(scheme, family, internal model): {target: (r2, row id)}} over M3 development-LODO r2 rows, superseded
    rows dropped. Rows without ``config.family`` are family P (phase-1 rows)."""
    rows, sup = [], set()
    with open(paths.REGISTRY_PATH) as fh:
        for line in fh:
            if "microbe" not in line:
                continue
            r = json.loads(line)
            if r.get("workstream") not in ("M3-microbe", "microbe"):
                continue
            s = r.get("supersedes")
            if s:
                sup.update(s if isinstance(s, list) else [s])
            rows.append(r)
    out: dict = defaultdict(dict)
    for r in rows:
        if r["id"] in sup or r.get("metric") != "r2" or r.get("split") not in SPLITS.values():
            continue
        cfg = r.get("config") if isinstance(r.get("config"), dict) else {}
        name = cfg.get("model")
        if not name:
            continue
        scheme = "lodo" if r["split"] == SPLITS["lodo"] else "lodo_x001"
        fam = cfg.get("family", "P")
        out[(scheme, fam, name)][r.get("target")] = (float(r["value"]), r["id"])
    return out


def mean_of(tab, scheme, fam, name, targets):
    v = tab.get((scheme, fam, name), {})
    if not all(t in v for t in targets):
        return None
    return sum(v[t][0] for t in targets) / len(targets)


def simplicity(name: str) -> int:
    if name in SIMPLICITY:
        return SIMPLICITY[name]
    if name.startswith("seqset"):
        return SIMPLICITY["neural"]
    if name.startswith("ridge"):
        return SIMPLICITY["ridge"]
    return SIMPLICITY["tree"]      # tree tables and fusions of tables


def select(tab, entries, fam, targets) -> dict:
    scored = []
    for name, track in entries:
        m = mean_of(tab, track, fam, name, targets)
        if m is not None:
            scored.append({"name": name, "track": track, "mean_r2": round(m, 4),
                           "rows": [tab[(track, fam, name)][t][1] for t in targets]})
    scored.sort(key=lambda d: -d["mean_r2"])
    top = scored[0]
    ties = [d for d in scored if top["mean_r2"] - d["mean_r2"] <= 0.005]
    pick = sorted(ties, key=lambda d: (simplicity(d["name"]), d["track"] != "lodo", -d["mean_r2"]))[0]
    return {"selected": pick, "ties_within_0.005": [(d["name"], d["track"], d["mean_r2"]) for d in ties],
            "ranking": scored}


def stronger(tab, fam, names, t, scheme="lodo"):
    have = [(tab[(scheme, fam, n)][t][0], n, tab[(scheme, fam, n)][t][1]) for n in names
            if t in tab.get((scheme, fam, n), {})]
    if len(have) < len(names):
        return None
    v, n, rid = max(have)
    return {"model": n, "r2": round(v, 4), "row": rid}


EVENT_MAPS = "docs/preregistration/microbe_event_maps.json"


def collect_artifacts(files) -> dict:
    """{file: sha256} of every listed artefact. A listed artefact that does not exist is refused, never dropped
    (I-05 review, info item)."""
    from sentinel.models.microbe import testlook as TL

    missing = [f for f in files if not (Path(f) if Path(f).is_absolute() else REPO / f).is_file()]
    if missing:
        raise SystemExit(f"listed artefacts do not exist: {missing}")
    return {f: TL.sha_file(f if Path(f).is_absolute() else REPO / f) for f in files}


def look_keys() -> dict:
    """The keys the look reads beyond the models: ``event_maps`` (``score_events``; I5-2) and the rev1 N-3 label text
    (I5-4), so that the FREEZE pins both."""
    from sentinel.models.microbe import testlook as TL

    return {"event_maps": EVENT_MAPS, "label_text": TL.LABEL_TEXT}


def main() -> int:
    tab = registry_table()
    pending = []
    # ---- M* (H-M3)
    entries = [(n, tr) for n in CANDIDATES_P for tr in ("lodo", "lodo_x001") if (tr, "P", n) in tab]
    sel_p = select(tab, entries, "P", PRIMARY)
    mstar = sel_p["selected"]
    tier0 = json.loads((paths.RUNS_ROOT / "microbe" / "cv" / "lodo" / "tier0_best_choice.json").read_text())
    pass_refs, comps = {}, set()
    for t in PRIMARY:
        refs = [tier0[t]["model"], stronger(tab, "P", ["rf_clr", "rf_clr_tuned"], t)["model"],
                stronger(tab, "P", ["xgb_clr", "xgb_clr_tuned"], t)["model"]]
        if mstar["name"].startswith("ens_"):
            refs.append("ens_ridge_clr+xgb_clr")          # protocol §10.3 fusion rule; brief X8
        if "context" in mstar["name"]:
            refs.append(stronger(tab, "P", ["rf_clr_context", "xgb_clr_context"], t)["model"])
        pass_refs[t] = refs
        comps |= set(refs)
    sota_p = {}
    for t in PRIMARY:
        cands = [n for n in PARITY if n != mstar["name"] and t in tab.get(("lodo", "P", n), {})]
        b = stronger(tab, "P", cands, t)
        sota_p[t] = b
    # ---- M*_GEO (H-GEO)
    sel_g = select(tab, [(n, "lodo") for n in GEO_ENTRIES.values()], "G", GEO)
    mgeo = sel_g["selected"]
    geo_refs, geo_sota = {}, {}
    missing_geo = [n for n in ("tier0_best", "rf_clr", "xgb_clr", "rf_clr_tuned", "xgb_clr_tuned")
                   if mean_of(tab, "lodo", "G", n, GEO) is None]
    if missing_geo:
        pending.append(f"family-G comparators without a full development table: {missing_geo} (amendment §6 hard "
                       "requirement; §7.7: GEO is descriptive if a required comparator is unfinished at the freeze)")
    for t in GEO:
        g = stronger(tab, "G", ["rf_clr", "rf_clr_tuned", "xgb_clr", "xgb_clr_tuned"], t)
        geo_refs[t] = ["tier0_best"] + ([g["model"]] if g else [])
        cands = [n for n in PARITY if n != mgeo["name"] and t in tab.get(("lodo", "G", n), {})]
        geo_sota[t] = stronger(tab, "G", cands, t)
    # ---- pending items that do not depend on the registry
    power = REPO / "docs" / "preregistration" / "microbe_geo_power.json"
    if not power.is_file():
        pending.append("GEO power file docs/preregistration/microbe_geo_power.json (authorised by ea81ee3cefbb; runs "
                       "after the xgb_clr_tuned G merge)")
    maps = TL.FREEZE_DIR / "microbe_event_maps.json"
    if not maps.is_file():
        pending.append("event-track development run (scripts/eval/events_microbe.py for M*) and its frozen sigma/"
                       "Platt maps (protocol §10.7: before the candidate)")
    pending += [
        "independent review (ruling I-05; lead commissions) of the GEO extension (sentinel/models/microbe/geo_look.py "
        "and its calls in scripts/eval/microbe_final.py; tests/test_microbe_geo_look.py), of this writer and of "
        "the guard pins",
        "git commit and public push before the freeze (lead commits under part-2 C1)",
    ]
    missing_gov = [f for f in GOVERNING if not (REPO / f).is_file()]
    if missing_gov:                       # I-05 review (info): a listed file is never dropped silently
        raise SystemExit(f"governing files listed but missing: {missing_gov}")
    gov = {f: sha(REPO / f) for f in GOVERNING}
    # artifacts and data pins the guard verifies before the claim (testlook.FREEZE_KEYS, verify_artifacts,
    # verify_data_pins); the GEO tables, the family-G tier-0 choice and the GEO power file join them (ruling I-05)
    runs = paths.RUNS_ROOT / "microbe"
    art_files = ["docs/preregistration/microbe_split.json", "docs/preregistration/microbe_split_lodo_x001.json",
                 str(runs / "cv" / "lodo" / "tier0_best_choice.json"),
                 str(runs / "cv_archv2" / "lodo" / "G" / "tier0_best_choice.json"),
                 "docs/preregistration/microbe_geo_power.json",
                 # review R7: the pre-fit driver, the code-pin script, the fixed plan and the pre-claim checks
                 "scripts/eval/microbe_prefit.py", "scripts/eval/microbe_code_pin.py",
                 "scripts/eval/microbe_prefit_close.py", "sentinel/models/microbe/prefit_look.py",
                 str(runs / "prefit" / "prefit_plan.json"),
                 # deviations 02: the strongest-simple-baseline pre-fit
                 "scripts/eval/microbe_prefit_extra.py", "sentinel/models/microbe/prefit_extra.py",
                 str(runs / "prefit" / "prefit_plan_extra.json"),
                 # deviations 06: the look's descriptive list and baseline plan, and the extra plan v2 they fitted
                 "sentinel/models/microbe/seed_rule.py", str(runs / "prefit" / "prefit_plan_extra_v2.json")]
    art_files.append(EVENT_MAPS)                                        # I5-2: required, emitted as event_maps
    artifacts = collect_artifacts(art_files)
    pins = {"microbe_wq": {"rel_dir": "processed/microbe_wq", "patterns": ["*.parquet"]},
            "microbe_wq_v1": {"rel_dir": "processed/microbe_wq_v1", "patterns": ["*.parquet"]},
            "microbe_wq_geo": {"rel_dir": "processed/microbe_wq_geo",
                               "patterns": ["dev_targets.parquet", "protected_labels.parquet", "ids.json"]}}
    for p in pins.values():
        p["content_sha256"] = TL.content_pin(p["rel_dir"], p["patterns"])
    # deviations 01 (option 2): the per-domain final models are fitted before the claim and pinned here
    pre = runs / "prefit"
    plan_f = pre / "prefit_plan.json"
    planned = len(json.loads(plan_f.read_text())["units"]) * 19 if plan_f.is_file() else None
    mans, n_states = {}, 0
    for part in ("P:timeout", "P:reserve", "G:timeout"):
        fam, route = part.split(":")
        mp = pre / f"prefit_manifest_{fam}_{route}.json"
        if mp.is_file():
            n = len(json.loads(mp.read_text())["units"])
            mans[part] = {"path": str(mp.relative_to(paths.RUNS_ROOT)), "sha256": sha(mp), "n_states": n}
            artifacts[str(mp)] = TL.sha_file(mp)
            n_states += n
    prefit = {"dir": str(pre.relative_to(paths.RUNS_ROOT)), "manifests": mans, "n_states": n_states,
              "planned_states": planned, "plan_sha256": sha(plan_f) if plan_f.is_file() else None}
    # review R1: the prefit block is emitted only when the coverage test the claim applies passes on these lists;
    # R2: it names the latest code-pin row (the lead stamps the reviewed one); R6: it pins the closed record
    from microbe_code_pin import latest_row

    from sentinel.models.microbe import prefit_look as PLK

    pin_row = latest_row()
    prefit["code_pin_row"] = pin_row["id"] if pin_row else None
    xm = {}
    for part in ("P:timeout", "P:reserve", "G:timeout"):              # deviations 02 manifests
        fam, route = part.split(":")
        mp = pre / f"prefit_manifest_extra_{fam}_{route}.json"
        if mp.is_file():
            xm[part] = {"path": str(mp.relative_to(paths.RUNS_ROOT)), "sha256": sha(mp),
                        "n_states": len(json.loads(mp.read_text())["units"])}
            artifacts[str(mp)] = TL.sha_file(mp)
    from sentinel.models.microbe import seed_rule as SR

    prefit["extra_manifests"] = xm
    prefit["descriptive_targets"] = list(SR.DESCRIPTIVE)           # deviations 06: ("log_tn",)
    closed = pre / PLK.CLOSED_NAME
    cov_err = None
    try:
        probe = {"model": {"name": mstar["name"], "track": mstar["track"], "comparators": sorted(comps),
                           "strongest_simple_baseline": sota_p},
                 "model_geo": {"name": mgeo["name"], "track": "lodo", "pass_refs": geo_refs,
                               "strongest_simple_baseline": geo_sota}, "prefit": prefit}
        PLK.check_coverage(probe, PLK.all_parts(probe))
    except Exception as e:  # noqa: BLE001 — reported as pending, never raised
        cov_err = f"{type(e).__name__}: {str(e)[:600]}"
    if cov_err or not closed.is_file():
        pending.insert(0, f"pre-fit not ready (deviations 01; review R1/R6): coverage "
                          f"{'FAILS: ' + cov_err if cov_err else 'passes'}; closed record "
                          f"{'present' if closed.is_file() else 'absent'} ({n_states} of {planned} states pinned). "
                          "No prefit block is emitted until both hold.")
        prefit = None
    else:
        prefit["closed"] = {"path": str(closed.relative_to(paths.RUNS_ROOT)), "sha256": sha(closed)}
        artifacts[str(closed)] = TL.sha_file(closed)
    from sentinel.models.microbe_r3.guard import stamped_shas

    d2 = "docs/preregistration/microbe_round3_deviations_02.md"
    d2_rows = stamped_shas().get(d2, {}).get(sha(REPO / d2))
    dev02_row = d2_rows[0] if d2_rows else "PENDING (lead stamp before the FREEZE)"
    if not d2_rows:
        pending.insert(0, f"lead stamp of {d2} (deviations 02, F16 option 2) before the FREEZE")
    rec = {
        "NOT_A_FREEZE": "candidate for lead review; the lead writes FREEZE_microbe.json (status FROZEN, authorised_by)",
        "status": "CANDIDATE", "authorised_by": "", "candidate_version": 2,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "authority": "LEAD_RULINGS_ROUND3_20261207 §B M3 NOW; amendment §11; rulings A3, B3, B8, B12, OQ4, OQ12",
        "split_sha256": TL.sha_file(TL.FREEZE_DIR / "microbe_split.json"),
        "scoring_code_sha256": TL.scoring_code_sha256(), "scoring_code_files": TL.frozen_files(),
        "governing_sha256": gov,
        "stamp_rows": {"amendment": "421854a9d225", "deviations_01": "ccbf6d0e2fb5", "v4mr_ruling": "fa48ff4c72bf",
                       "deviations_02 (EA key)": "3df99e7999f8", "power_script_authorisation": "ea81ee3cefbb",
                       "deviations_03": "1add9b88f0af", "d1_gate": "f24d408cb4fe (supersedes 0dd1bce4203f)",
                       "round3_amendment (also arch-v2 deviations 04), route file, novelty check": "4df0147dcb8a",
                       "round3_deviations_01 (option 2)": "ba92ca8e27d6",
                       "round3_deviations_02 (option 2, F16)": dev02_row,
                       "no_tabpfn_ruling_rev1": "646092e919b2", "no_tabpfn_ruling": "e84863dd805e",
                       "round3_deviations_03 (DG rulings)": "ab77d61a2861",
                       "round3_deviations_04 (R3-A review fixes; D4 rulings)": "31f52418ff46",
                       "round3_deviations_05 (no TabPFN)": "59f169e2047d",
                       "round3_deviations_06 (non-TabPFN baselines; D6-1..D6-4)": "591811d53920"},
        "model": {"name": mstar["name"], "track": mstar["track"], "family": "H-M3 (8 targets x 2 routes = 16)",
                  "comparators": sorted(comps), "pass_refs": pass_refs, "n_hypotheses": 2 * len(PRIMARY),
                  "selection": sel_p, "declared_candidates": CANDIDATES_P, "not_eligible": NOT_ELIGIBLE_P,
                  "strongest_simple_baseline": sota_p,
                  "wording": "community (V4-harmonised exact sequence units) fusion; ensembles credited only beside "
                             "the matched baseline-only ensemble ens_ridge_clr+xgb_clr (X8)"},
        "model_geo": {"name": mgeo["name"], "track": "lodo", "family": "H-GEO (8 targets, separate Holm family)",
                      "entries": GEO_ENTRIES, "selection": sel_g, "pass_refs": geo_refs,
                      "strongest_simple_baseline": geo_sota, "n_hypotheses": len(GEO),
                      "wording": ("table model with taxonomy labels; no architecture label (ruling B12)"
                                  if mgeo["name"] == "xgb_v4mr" else "")},
        "looks": {"M3/test": {"routes": ["timeout", "reserve"], "role": "primary",
                              "families": ["H-M3 (16 hypotheses)", "H-GEO (8; timeout route only)"]},
                  "M3/test_b": {"role": "secondary", "status": "data not yet available (NEON RELEASE-2027)"}},
        "artifacts": artifacts, "data_snapshots": pins, "prefit": prefit,
        **look_keys(),                                                        # I5-2 event_maps; I5-4 label text
        "d1_gate": {"outcome": "fail", "rows": ["0dd1bce4203f", "f24d408cb4fe"],
                    "condition_1": "mean 0.1857 vs threshold 0.294", "condition_2": "0 of 8 targets >= +0.03"},
        "not_run": NOT_RUN,
        "pending": pending,
    }
    out = TL.FREEZE_DIR / TL.CANDIDATE_NAME
    with TrainingRun("M3-microbe", "microbe_round3:freeze_candidate_v2", config={"out": str(out)},
                     data=["registry"], iteration="round3",
                     plan_ref="LEAD_RULINGS_ROUND3_20261207 §B M3 NOW; amendment §11.2") as run:
        out.write_text(json.dumps(rec, indent=1, default=str))
        run.note(f"M*={mstar['name']}@{mstar['track']} {mstar['mean_r2']}; M*_GEO={mgeo['name']} {mgeo['mean_r2']}; "
                 f"{len(pending)} pending items")
    print(out, sha(out))
    print(json.dumps({"M*": mstar, "M*_GEO": mgeo, "pending": pending}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
