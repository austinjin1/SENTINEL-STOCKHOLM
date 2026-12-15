# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""End-to-end NEON scoring with the strongest-simple-baseline columns (round-3 deviations 02). SYNTHETIC data only.

``scripts/eval/microbe_final.py:score`` is run on a sealed look in a sandbox, and through it
``geo_look.score``. The real registry, runs root, data root and freeze directory are never touched.

Each target is built for one case:
- `log_sc` (P) and `ph` (G): beat every other reference, but lose to the strongest simple baseline → not eligible.
  This fails if the baseline comparison is removed.
- `log_doc` (P): a descriptive target of deviations 02 §4.2. It beats its references and a deliberately weak baseline
  column, so it is eligible unless the descriptive list holds. This fails if the list is removed.
- `do` (P) and `log_cl` (G): beat everything → eligible. The baseline record must exist and show a positive,
  Holm-rejected difference, so this fails if the comparison is removed.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.data import microbe_geo as G
from sentinel.models.microbe import geo_look as GEO
from sentinel.models.microbe import testlook as TL
from sentinel.models.microbe.design import TARGET_NAMES, TARGETS

REPO = Path(__file__).resolve().parents[1]
LOOK = "M3/test"
REAL_LOOKS = paths.RUNS_ROOT / "microbe" / "test_looks"


def _driver():
    spec = importlib.util.spec_from_file_location("microbe_final_ssb", REPO / "scripts/eval/microbe_final.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def no_escape():
    assert not REAL_LOOKS.exists()
    yield
    assert not REAL_LOOKS.exists()


def _ids(prefix, n_dom=16, per=10):
    ids, dom, site = [], [], []
    for d in range(n_dom):
        for j in range(per):
            ids.append(f"{prefix}{d:02d}{j:02d}")
            dom.append(f"D{d:02d}")
            site.append(f"D{d:02d}-S{j % 2}")
    return ids, dom, site


@pytest.fixture()
def look(tmp_path, monkeypatch):
    for attr, sub in (("RUNS_ROOT", "runs"), ("DATA_ROOT", "data"), ("PROCESSED", "data/processed")):
        monkeypatch.setattr(paths, attr, tmp_path / sub)
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    fdir = tmp_path / "prereg"
    fdir.mkdir()
    (fdir / "microbe_split.json").write_text("{}")
    monkeypatch.setattr(TL, "FREEZE_DIR", fdir)
    rng = np.random.default_rng(7)
    to, dom_t, site_t = _ids("T")
    rs, dom_r, site_r = _ids("R")
    ids, dom, site = to + rs, dom_t + dom_r, site_t + site_r
    Y = pd.DataFrame({t: rng.normal(size=len(ids)) for t in TARGET_NAMES}, index=ids)
    S = pd.DataFrame({"sample_id": ids, "domain_id": dom, "site_id": site, "source_product": "DP1.20141.002",
                      "collect_date": pd.Timestamp("2024-05-01"),
                      "chem_match": ["time" if i % 7 == 0 else "parent" for i in range(len(ids))]})   # I5-1
    for t, (raw, how, _) in TARGETS.items():
        S[raw] = (10 ** Y[t] if how == "log10" else Y[t]).to_numpy()
    for n in ("microbe_wq", "microbe_wq_v1"):
        (paths.PROCESSED / n).mkdir(parents=True)
        (S if n == "microbe_wq" else S.iloc[:0]).to_parquet(paths.PROCESSED / n / "samples.parquet")
    GY = pd.DataFrame({t: rng.normal(size=len(to)) for t in G.GEO_TARGETS}, index=to)
    gdir = tmp_path / "geo"
    gdir.mkdir()
    GY.reset_index(names="sample_id").to_parquet(gdir / "protected_labels.parquet")
    monkeypatch.setattr(G, "dataset_dir", lambda root=None: gdir)
    monkeypatch.setattr(GEO, "tier0_choice", lambda track: {t: {"model": "gt0"} for t in G.GEO_TARGETS})
    monkeypatch.setattr(GEO, "underpowered", lambda: {})
    t0 = paths.RUNS_ROOT / "microbe" / "cv" / "lodo"            # the pinned P tier-0 choice (F-1: the tier-0 role)
    t0.mkdir(parents=True)
    (t0 / "tier0_best_choice.json").write_text(json.dumps({t: {"model": "ref1"} for t in TARGET_NAMES}))

    rec = {"created": "2026-12-08", "status": "FROZEN", "authorised_by": "lead (test)",
           "split_sha256": TL.sha_file(fdir / "microbe_split.json"), "scoring_code_sha256": "abc",
           "looks": {LOOK: {}}, "data_snapshots": {"d": {}}, "artifacts": {"a": "b"},
           "model": {"name": "cand", "track": "lodo", "comparators": ["ref1"],
                     "pass_refs": {t: ["ref1"] for t in TARGET_NAMES}},
           "model_geo": {"name": "gcand", "track": "lodo",
                         "pass_refs": {t: ["tier0_best", "gref"] for t in G.GEO_TARGETS}}}
    (fdir / TL.FREEZE_NAME).write_text(json.dumps(rec))
    fr = TL.load_freeze(fdir / TL.FREEZE_NAME, check_code=False)
    TL.claim(LOOK, fr)
    out = TL.pred_dir(LOOK)
    out.mkdir(parents=True)

    def noise(n):
        return rng.normal(size=n)

    GOOD_P = ("log_sc", "do", "log_tn", "log_turb")           # log_turb: seed 2 of the candidate loses (B4)
    seeds_rec = {"P": {}, "ssb": {}}
    for route, rid in (("timeout", to), ("reserve", rs)):
        y = Y.loc[rid]
        n = len(rid)
        cand_s = {}
        for sd in (0, 1, 2):
            cand_s[sd] = pd.DataFrame({t: (y[t].to_numpy() + 0.3 * noise(n)
                                           if t in GOOD_P and not (t == "log_turb" and sd == 2) else
                                           (noise(n) if t in GOOD_P else 0.0 * noise(n) + y["log_tp"].to_numpy() * 0))
                                       for t in TARGET_NAMES}, index=rid)
        ref = pd.DataFrame({t: (noise(n) if t in GOOD_P else 0.0) for t in TARGET_NAMES}, index=rid)
        ssb = pd.DataFrame({"log_sc": y["log_sc"].to_numpy() + 0.05 * noise(n),    # better than the candidate
                            "do": noise(n),                                          # weaker than the candidate
                            "log_tn": noise(n),                                      # weak; descriptive (dev02, 06)
                            "log_turb": noise(n)}, index=rid)                        # weak; B4 decides
        sum(cand_s.values()).div(3).to_parquet(out / f"{route}__cand.parquet")
        for sd, f in cand_s.items():
            f.to_parquet(out / f"{route}__cand__seed{sd}.parquet")
        ref.to_parquet(out / f"{route}__ref1.parquet")
        ref.to_parquet(out / f"{route}__ref1__seed0.parquet")                      # deterministic comparator
        ssb.to_parquet(out / f"{route}__ssb.parquet")
        for sd in (0, 1, 2):
            ssb.to_parquet(out / f"{route}__ssb__seed{sd}.parquet")
        seeds_rec["P"][route] = {"cand": [0, 1, 2], "ref1": [0]}
        seeds_rec["ssb"][route] = {t: [0, 1, 2] for t in ssb.columns}
    (out / "seeds.json").write_text(json.dumps(seeds_rec))
    gy = GY.loc[to]
    ng = len(to)
    GOOD_G = ("ph", "log_cl", "log_so4")                                             # log_so4: seed 1 loses (B4)
    gc_s = {sd: pd.DataFrame({t: (gy[t].to_numpy() + 0.3 * noise(ng)
                                  if t in GOOD_G and not (t == "log_so4" and sd == 1) else noise(ng))
                              for t in G.GEO_TARGETS}, index=to) for sd in (0, 1, 2)}
    gmean = sum(gc_s.values()).div(3)
    gmean.to_parquet(out / f"{GEO.PREFIX}gcand.parquet")
    for sd, f in gc_s.items():
        f.to_parquet(out / f"{GEO.PREFIX}gcand__seed{sd}.parquet")
    for nm in ("gt0", "gref"):
        f = pd.DataFrame({t: (noise(ng) if t in GOOD_G else gmean[t]) for t in G.GEO_TARGETS}, index=to)
        f.to_parquet(out / f"{GEO.PREFIX}{nm}.parquet")
        f.to_parquet(out / f"{GEO.PREFIX}{nm}__seed0.parquet")
    gssb = pd.DataFrame({"ph": gy["ph"].to_numpy() + 0.05 * noise(ng), "log_cl": noise(ng), "log_so4": noise(ng)},
                        index=to)
    gssb.to_parquet(out / f"{GEO.PREFIX}ssb.parquet")
    gssb.to_parquet(out / f"{GEO.PREFIX}ssb__seed0.parquet")
    (out / GEO.IDS).write_text(json.dumps({"timeout": list(to), "models": ["gcand", "gt0", "gref"], "track": "lodo",
                                           "seeds": {"gcand": [0, 1, 2], "gt0": [0], "gref": [0]},
                                           "ssb_seeds": {t: [0] for t in gssb.columns}}))
    (out / "test_ids.json").write_text(json.dumps({"timeout": to, "reserve": rs}))
    TL.seal_predictions(LOOK)
    return fr


def _rows():
    return [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines() if x.strip()]


def test_label_eligibility_needs_the_baseline_win_and_excludes_the_descriptive_targets(look):
    summary = _driver().score(look, LOOK)
    rows = _rows()
    hm3 = {(r["split"].rsplit("/", 1)[1], r["target"]): r["extra"] for r in rows
           if r["metric"] == "r2" and r["split"] in ("M3/test/timeout", "M3/test/reserve")}
    for route in ("timeout", "reserve"):
        a = hm3[(route, "log_sc")]                    # beats its reference, loses to its strongest baseline
        assert a["passes_all_refs"] is True and a["label_eligible"] is False
        assert a["vs_strongest_simple_baseline"]["diff"] < 0 and a["vs_strongest_simple_baseline"]["holm_both"] is False
        b = hm3[(route, "log_tn")]                    # descriptive (deviations 02 §4.2; 06), whatever its baseline
        assert b["passes_all_refs"] is True and b["label_eligible"] is False
        assert b["vs_strongest_simple_baseline"]["status"].startswith("descriptive")
        c = hm3[(route, "do")]                        # beats everything
        assert c["passes_all_refs"] is True and c["label_eligible"] is True
        assert c["vs_strongest_simple_baseline"]["holm_both"] is True and c["vs_strongest_simple_baseline"]["diff"] > 0
        e = hm3[(route, "log_turb")]                  # beats everything in the seed mean; seed 2 loses (B4)
        assert e["passes_all_refs"] is True and e["vs_strongest_simple_baseline"]["holm_both"] is True
        assert e["b4_seeds"]["pass"] is False and e["label_eligible"] is False
        assert c["b4_seeds"]["pass"] is True and c["b4_seeds"]["candidate_seeds"] == 3
    elig = [r for r in rows if r["metric"] == "hm3_label_eligible"][0]
    assert elig["extra"]["eligible"] == ["reserve|do", "timeout|do"] and summary["label_eligible"] == elig["extra"]["eligible"]
    geo = {r["target"]: r["extra"] for r in rows if r["metric"] == "r2" and r["split"] == "M3/test/geo"}
    assert geo["ph"]["passes_all_refs"] is True and geo["ph"]["label_eligible"] is False
    assert geo["ph"]["vs_strongest_simple_baseline"]["holm_both"] is False
    assert geo["log_cl"]["passes_all_refs"] is True and geo["log_cl"]["label_eligible"] is True
    assert geo["log_so4"]["passes_all_refs"] is True and geo["log_so4"]["b4_seeds"]["pass"] is False
    assert geo["log_so4"]["label_eligible"] is False
    gsum = [r for r in rows if r["metric"] == "hgeo_targets_passing"][0]
    assert gsum["extra"]["label_eligible"] == ["log_cl"]


def test_i5_1_and_i5_4_the_single_pass_logs_the_time_match_sensitivity_and_the_label_text(look):
    """I-05 review I5-1 and I5-4 (failing before the fix):
    - the registered sensitivity without time-matched chemistry is logged in the same pass, for the grab targets of
      both routes and for every GEO target, as descriptive rows;
    - every label row carries the rev1 N-3 text."""
    _driver().score(look, LOOK)
    rows = _rows()
    sens = {(r["split"], r["target"]): r["extra"] for r in rows if r["metric"] == "r2_sens_no_time_match"}
    for route in ("timeout", "reserve"):
        for t in ("log_tn", "log_tp", "log_doc", "log_no3"):
            ex = sens[(f"M3/test/{route}/sens_no_time_match", t)]
            assert ex["descriptive"] is True and ex["n_time_matched_excluded"] > 0 and ex["label_text"] == TL.LABEL_TEXT
    assert {t for (sp, t) in sens if sp == "M3/test/geo/sens_no_time_match"} == set(G.GEO_TARGETS)
    for r in rows:
        if r["metric"] in ("r2", "hm3_label_eligible", "hm3_targets_passing", "hgeo_targets_passing"):
            assert r["extra"]["label_text"] == TL.LABEL_TEXT, r["metric"]


@pytest.mark.parametrize("mutation", ["no_descriptive_list", "no_baseline_comparison", "no_seed_rule"])
def test_the_assertions_bite_when_a_rule_is_removed(look, monkeypatch, mutation):
    """Mutation check of the test above: with the descriptive list emptied, `log_tn` becomes eligible; with the
    baseline comparison neutralised (every baseline 'beaten'), `log_sc` and `ph` become eligible."""
    from sentinel.models.microbe import prefit_extra as PX

    from sentinel.models.microbe import seed_rule as SR

    if mutation == "no_descriptive_list":
        monkeypatch.setattr(SR, "DESCRIPTIVE", ())
    elif mutation == "no_seed_rule":
        real_b4 = SR.b4_check
        monkeypatch.setattr(SR, "b4_check", lambda hyps, n_boot=2000, **kw: {        # F-1: family_keys passed on
            k: {**v, "pass": True} for k, v in real_b4(hyps, n_boot, **kw).items()})
    else:                     # the baseline comparison removed everywhere: the seed-mean test and its B4 seed pairs
        real = PX.ssb_compare
        monkeypatch.setattr(PX, "ssb_compare", lambda recs, n_boot=2000: {
            k: {**v, "holm_both": True} for k, v in real(recs, n_boot).items()})
        real_b4 = SR.b4_check
        monkeypatch.setattr(SR, "b4_check", lambda hyps, n_boot=2000, **kw: real_b4(
            {k: (*h[:4], {r: v for r, v in h[4].items() if r != "strongest_simple_baseline"}) for k, h in hyps.items()},
            n_boot, **kw))
    _driver().score(look, LOOK)
    rows = _rows()
    hm3 = {(r["split"].rsplit("/", 1)[1], r["target"]): r["extra"] for r in rows
           if r["metric"] == "r2" and r["split"] in ("M3/test/timeout", "M3/test/reserve")}
    geo = {r["target"]: r["extra"] for r in rows if r["metric"] == "r2" and r["split"] == "M3/test/geo"}
    if mutation == "no_descriptive_list":
        assert hm3[("timeout", "log_tn")]["label_eligible"] is True
    elif mutation == "no_seed_rule":
        assert hm3[("timeout", "log_turb")]["label_eligible"] is True and geo["log_so4"]["label_eligible"] is True
    else:
        assert hm3[("timeout", "log_sc")]["label_eligible"] is True and geo["ph"]["label_eligible"] is True


def test_b1_geo_b4_holm_families_are_keyed_by_role(look, monkeypatch):
    """NEON delta review B-1 (failing before the fix). GEO's B4 grouped the comparators by MODEL, so a target whose
    tier-0 role is filled by another model fell out of its role's Holm family (a family of one). Keyed by role,
    every GEO target carries the same comparator keys: the two roles and the baseline."""
    from sentinel.models.microbe import seed_rule as SR

    odd = sorted(G.GEO_TARGETS)[0]
    monkeypatch.setattr(GEO, "tier0_choice", lambda track: {t: {"model": "gref" if t == odd else "gt0"}
                                                            for t in G.GEO_TARGETS})
    seen = []
    real = SR.b4_check

    def spy(hyps, n_boot=2000, **kw):                              # F-1: family_keys passed on
        seen.append({k: sorted(h[4]) for k, h in hyps.items()})
        return real(hyps, n_boot, **kw)

    monkeypatch.setattr(SR, "b4_check", spy)
    _driver().score(look, LOOK)
    geo = [h for h in seen if set(h) <= set(G.GEO_TARGETS) and h]
    assert len(geo) == 1, "one B4 call for the GEO family"
    keys = {tuple(k for k in v if k != "strongest_simple_baseline") for v in geo[0].values()}
    assert len(keys) == 1 and {GEO.ROLE_TIER0, GEO.ROLE_GENUS} <= set(next(iter(keys))), keys



# ------------------------------------------------------------------------------------------------ I-05 re-review R-1
# Each test edits the sandbox AFTER the seal (labels and chem_match are read only at scoring), as the reviewer's
# probes do (scratchpad r1probe/test_r1_probe.py, probes A-C, adopted below). Every one fails on 8f8499946f6a.
def _samples():
    f = paths.PROCESSED / "microbe_wq" / "samples.parquet"
    return f, pd.read_parquet(f)


def _count(rows, metric, split=None):
    return sum(1 for r in rows if r["metric"] == metric and (split is None or r["split"] == split))


def _decision_rows_written(rows):
    """Every family's decision rows: H-M3 (both), H-GEO, and no NaN value anywhere."""
    assert _count(rows, "hm3_targets_passing") == 1 and _count(rows, "hm3_label_eligible") == 1
    assert _count(rows, "hgeo_targets_passing") == 1
    assert all(np.isfinite(r["value"]) for r in rows)


def _short(ids, cm, n_time=8, n_other=4):
    """12 labelled rows, only ``n_other`` outside the time-matched chemistry: scored, but the sensitivity is short."""
    return set([i for i in ids if cm[i] == "time"][:n_time]) | set([i for i in ids if cm[i] != "time"][:n_other])


@pytest.mark.parametrize("where", ["row_after_the_first_target", "sensitivity_after_the_first_target"])
def test_r1_a_fault_after_the_first_geo_target(look, monkeypatch, where):
    """R-1 (both cases fail on 8f8499946f6a):
    - a confirmatory row that cannot be logged (the SECOND GEO target's row does not serialise) leaves NO GEO row:
      every row is checked before the first is written, and the driver records the family as not scored;
    - a fault in the descriptive sensitivity after its first target never stops the family: every decision row is
      written and the failure is recorded on the GEO decision row."""
    from sentinel.models.microbe import seed_rule as SR

    if where == "row_after_the_first_target":
        monkeypatch.setattr(GEO, "underpowered", lambda: {G.GEO_TARGETS[1]: {("tuple", "key"): 1}})
    else:
        real_sens = SR.time_match_sensitivity

        def fault(S, P, cand, refs, targets, n_boot=2000, labels=None):
            if labels is None:                                              # the H-M3 call
                return real_sens(S, P, cand, refs, targets, n_boot=n_boot)
            real_sens(S, P, cand, refs, list(targets)[:1], n_boot=n_boot, labels=labels)
            raise RuntimeError("injected fault after the first GEO target (sensitivity)")
        monkeypatch.setattr(SR, "time_match_sensitivity", fault)
    summary = _driver().score(look, LOOK)
    rows = _rows()
    assert _count(rows, "hm3_targets_passing") == 1 and _count(rows, "hm3_label_eligible") == 1
    geo = [r for r in rows if r["split"].startswith("M3/test/geo")]
    if where == "row_after_the_first_target":
        assert geo == [] and summary["geo"]["status"] == "not scored"
        ns = [r for r in rows if r["metric"] == "geo_family_not_scored"]
        assert len(ns) == 1 and "keys must be" in ns[0]["extra"]["error"]
    else:
        _decision_rows_written(rows)
        dec = [r for r in rows if r["metric"] == "hgeo_targets_passing"][0]["extra"]
        assert "injected fault after the first GEO target" in dec["sensitivity_failed"]
        assert _count(rows, "r2", "M3/test/geo") == len(G.GEO_TARGETS)
        assert _count(rows, "r2_sens_no_time_match", "M3/test/geo/sens_no_time_match") == 0


def test_r1_the_hm3_family_completes_with_a_short_sensitivity_record(look):
    """R-1 item 4, H-M3 (fails on 8f8499946f6a: ``log_result`` refused the NaN row and ``score`` raised after the
    seal, before the decision rows). Timeout ``log_tp`` keeps 12 labels, 4 outside the time-matched chemistry."""
    f, S = _samples()
    cm = dict(zip(S["sample_id"], S["chem_match"].astype(str)))
    keep = _short([i for i in S["sample_id"] if i.startswith("T")], cm)
    raw = TARGETS["log_tp"][0]
    S[raw] = [v if i in keep or not i.startswith("T") else np.nan for i, v in zip(S["sample_id"], S[raw])]
    S.to_parquet(f)
    summary = _driver().score(look, LOOK)
    rows = _rows()
    _decision_rows_written(rows)
    dec = [r for r in rows if r["metric"] == "hm3_targets_passing"][0]["extra"]
    assert set(dec["sensitivity_not_estimable"]) == {"timeout|log_tp"} and dec["sensitivity_failed"] == {}
    assert summary["sensitivity_not_estimable"] == dec["sensitivity_not_estimable"]
    sens = {(r["split"], r["target"]) for r in rows if r["metric"] == "r2_sens_no_time_match"}
    assert ("M3/test/timeout/sens_no_time_match", "log_tp") not in sens
    assert ("M3/test/timeout/sens_no_time_match", "log_tn") in sens                 # the others are still logged
    assert ("M3/test/timeout", "log_tp") in {(r["split"], r["target"]) for r in rows if r["metric"] == "r2"}


def test_r1_the_geo_family_completes_with_a_short_sensitivity_record(look):
    """R-1 item 4, H-GEO (fails on 8f8499946f6a: GEO rows were logged, then the NaN row stopped the family before its
    decision row). ``log_ca`` keeps 12 labels, 4 outside the time-matched chemistry."""
    gdir = G.dataset_dir()
    tab = pd.read_parquet(gdir / "protected_labels.parquet")
    _, S = _samples()
    cm = dict(zip(S["sample_id"], S["chem_match"].astype(str)))
    keep = _short(tab["sample_id"].tolist(), cm)
    tab["log_ca"] = [x if i in keep else np.nan for i, x in zip(tab["sample_id"], tab["log_ca"])]
    tab.to_parquet(gdir / "protected_labels.parquet")
    _driver().score(look, LOOK)
    rows = _rows()
    _decision_rows_written(rows)
    dec = [r for r in rows if r["metric"] == "hgeo_targets_passing"][0]["extra"]
    assert set(dec["sensitivity_not_estimable"]) == {"log_ca"} and dec["sensitivity_failed"] is None
    assert _count(rows, "r2", "M3/test/geo") == len(G.GEO_TARGETS)
    assert _count(rows, "r2_sens_no_time_match", "M3/test/geo/sens_no_time_match") == len(G.GEO_TARGETS) - 1


def test_r1_probe_a_a_route_almost_entirely_time_matched(look):
    """Reviewer probe A (fails on 8f8499946f6a): every reserve row but 5 is time-matched, so no reserve grab target
    has a sensitivity estimate. ``score`` completes and every decision row is written."""
    f, S = _samples()
    r = np.flatnonzero(S["sample_id"].str.startswith("R").to_numpy())
    cm = S["chem_match"].astype(object).to_numpy().copy()
    cm[r] = "time"
    cm[r[:5]] = "parent"
    S["chem_match"] = cm
    S.to_parquet(f)
    _driver().score(look, LOOK)
    rows = _rows()
    _decision_rows_written(rows)
    dec = [r for r in rows if r["metric"] == "hm3_targets_passing"][0]["extra"]
    assert set(dec["sensitivity_not_estimable"]) == {f"reserve|{t}" for t in ("log_tn", "log_tp", "log_doc", "log_no3")}


def test_r1_probe_b_a_grab_target_under_10_labels(look):
    """Reviewer probe B (fails on 8f8499946f6a): reserve ``log_doc`` keeps 5 labels, so the main loop skips it, but
    the sensitivity still runs for it. ``score`` completes and every decision row is written."""
    f, S = _samples()
    raw = TARGETS["log_doc"][0]
    r = np.flatnonzero(S["sample_id"].str.startswith("R").to_numpy())
    v = S[raw].to_numpy(float).copy()
    v[r[5:]] = np.nan
    S[raw] = v
    S.to_parquet(f)
    _driver().score(look, LOOK)
    rows = _rows()
    _decision_rows_written(rows)
    dec = [r for r in rows if r["metric"] == "hm3_targets_passing"][0]["extra"]
    assert "reserve|log_doc" in dec["sensitivity_not_estimable"]
    assert ("M3/test/reserve", "log_doc") not in {(r["split"], r["target"]) for r in rows if r["metric"] == "r2"}


def test_r1_probe_c_a_geo_target_under_10_rows_outside_time_matching(look):
    """Reviewer probe C (fails on 8f8499946f6a: a partial GEO family and no decision row): ``do_sat`` keeps 12
    labels, 4 outside the time-matched chemistry. The GEO family is complete."""
    gdir = G.dataset_dir()
    tab = pd.read_parquet(gdir / "protected_labels.parquet")
    _, S = _samples()
    cm = dict(zip(S["sample_id"], S["chem_match"].astype(str)))
    t = sorted(set(G.GEO_TARGETS) - {"ph", "log_cl", "log_so4"})[0]
    keep = _short(tab["sample_id"].tolist(), cm)
    tab[t] = [x if i in keep else np.nan for i, x in zip(tab["sample_id"], tab[t])]
    tab.to_parquet(gdir / "protected_labels.parquet")
    _driver().score(look, LOOK)
    rows = _rows()
    _decision_rows_written(rows)
    dec = [r for r in rows if r["metric"] == "hgeo_targets_passing"][0]["extra"]
    assert t in dec["sensitivity_not_estimable"] and _count(rows, "r2", "M3/test/geo") == len(G.GEO_TARGETS)


def test_f1_g1_the_decision_rows_record_role_holm_with_m_fixed(look):
    """Pre-freeze review F-1/G-1 (fails on 52334f124db3). Reserve log_doc keeps 5 labels, so it is not scored: it stays
    in every H-M3 role family as not rejected (m = 16) and is listed. H-GEO records m = 8 the same way."""
    f, S = _samples()
    raw = TARGETS["log_doc"][0]
    r = np.flatnonzero(S["sample_id"].str.startswith("R").to_numpy())
    v = S[raw].to_numpy(float).copy()
    v[r[5:]] = np.nan
    S[raw] = v
    S.to_parquet(f)
    _driver().score(look, LOOK)
    rows = _rows()
    h = [r for r in rows if r["metric"] == "hm3_targets_passing"][0]["extra"]["holm"]
    assert h["m"] == 16 and h["grouping"].startswith("reference role") and "reserve|log_doc" in h["hypotheses_not_scored"]
    assert all("reserve|log_doc" in v for v in h["filled_as_not_rejected"].values())
    g = [r for r in rows if r["metric"] == "hgeo_targets_passing"][0]["extra"]["holm"]
    assert g["m"] == 8 and g["targets_not_scored"] == []
    vs = [r["extra"]["vs"] for r in rows if r["metric"] == "r2" and r["split"] == "M3/test/timeout"]
    assert all(c["holm_m"] == 16 and c["role"] == "tier0" for x in vs for c in x.values())
