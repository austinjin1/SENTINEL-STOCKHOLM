# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Post-look water-body sensitivity script of the M2S look (lead ruling O19 as extended by O30 F2):
``scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py``. Synthetic sealed looks only, claimed, sealed and scored by the
look's own functions (``looks.claim``, ``looks.seal_predictions``, ``orbitv2_test_s.score`` / ``build_registration`` /
``write_scores``, ``looks.mark_scored``) in a temporary runs root and a temporary registry. Nothing here reads a
protected row or the real registry. ``WBS_SCRIPT`` may name a mutated copy of the script (mutation checks)."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.models.orbit_v2 import claims as CL
from sentinel.models.orbit_v2 import lookextra as LX
from sentinel.models.orbit_v2 import looks as LK

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(os.environ.get("WBS_SCRIPT") or REPO / "scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py")
LOOK = LK.LOOKS[0]
B = 30
CAND = "c" * 64
REAL_SHA = "f" * 64
SM = {"v1_networks": 3, "v2": True, "track_n": False, "descriptive": [],
      "comparators": ["mdn_b", "gbm", "knn", "mdn_b+gbm", "season_loc_gbm", "trophic_ols"]}
TARGETS = ("chla", "secchi", "tss", "turbidity")
N_BLOCKS, N_WB = 24, 40
T_PIN, T_CLAIM = "2026-12-14T10:00:00+00:00", "2026-12-14T11:00:00+00:00"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def LS():
    return _load("orbitv2_test_s_wbs", REPO / "scripts/eval/orbitv2_test_s.py")


@pytest.fixture(scope="module")
def W(LS):
    mod = _load("orbit_m2s_wb_sensitivity_t", SCRIPT)
    mod.REPO = REPO                   # a mutated copy lives outside the repository
    mod._LOOK_MOD = LS                # import the look module once
    return mod


def _status(power=None):
    ps = {"H1-S": {"chla": {"status": "primary"}},
          "H2-S": {"secchi": {"status": "confirmatory"}, "tss": {"status": "confirmatory"},
                   "turbidity": {"status": "descriptive"}},
          "TrackN": {t: {"status": "no SENTINEL claim"} for t in ("tp", "tn", "doc")},
          "small_lakes": {"chla": {"status": "confirmatory"}, "secchi": {"status": "descriptive"},
                          "tss": {"status": "descriptive"}, "turbidity": {"status": "descriptive"}}}
    for (f, t), st in (power or {}).items():
        ps[f][t] = {"status": st}
    return ps


def _freeze(real: bool, **kw):
    z = {"under_powered": False, "mde80": {"mdn_b": 5.0}, "val_gain": {"mdn_b": 10.0}}
    up = {f: {t: {a: dict(z) for a in v["arms"]} for t in v["targets"]} for f, v in CL.FAMILIES.items()
          if f != "TrackN"}
    return {"_sha256": REAL_SHA if real else "dryrun:lbl", "data_version": "wbtest", "test_s_primary_cell": "all_rows",
            "power_status": _status(), "sealed_models": dict(SM), "under_powered": up, "candidate_sha256": CAND,
            "scoring_code_sha256": "s" * 64, **kw}


def _table(n=160, seed=3, nan_member=False):
    rs = np.random.default_rng(seed)
    out = []
    for t in TARGETS:
        i = np.arange(n)
        y = rs.normal(1.0, 0.4, n)
        d = {"target": t, "row_id": [f"{t}{k}" for k in i], "block": [f"b{k % N_BLOCKS}" for k in i],
             "waterbody": [f"L{(k * 7) % N_WB}" for k in i], "scene_disjoint": i % 2 == 0,
             "scene_disjoint_r9c": i % 2 == 0, "small_lake": i % 3 == 0, "ntu_class": True,
             "source": np.where(i % 4 == 0, "aquacorr", "wqp"), "year": 2016 + i % 8, "n_context": i % 3,
             "dist_train_km": rs.uniform(0, 40, n), "added": False, "y": y, "censored": False, "y_dl": np.nan}
        for m, sd in (("v1", 0.15), ("v2", 0.14), ("cmp:mdn_b", 0.30), ("cmp:gbm", 0.33), ("cmp:knn", 0.5),
                      ("cmp:mdn_b+gbm", 0.28), ("cmp:season_loc_gbm", 0.4), ("cmp:trophic_ols", 0.45)):
            d[m] = y + rs.normal(0, sd, n)
        for s in range(SM["v1_networks"]):
            d[f"v1@s{s}"] = y + rs.normal(0, 0.17, n)
        for u in range(3):
            d[f"v2@unit{u}"] = y + rs.normal(0, 0.16, n)
            for k in range(3):
                d[f"v2@u{u}i{k}"] = y + rs.normal(0, 0.18, n)
        out.append(pd.DataFrame(d))
    tab = pd.concat(out, ignore_index=True)
    if nan_member:
        tab.loc[0, "v2@u1i2"] = np.nan
    return tab


class Reg:
    """A temporary registry file read by the script (``paths.REPO_ROOT/results/registry.jsonl``)."""

    def __init__(self, root: Path):
        self.path = root / "results" / "registry.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    def log(self, ts=None, **k):
        e = {"id": uuid.uuid4().hex[:12],
             "timestamp": ts or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **k}
        with self.path.open("a") as fh:
            fh.write(json.dumps(e, default=str) + "\n")
        return e

    def rows(self, **match):
        return [r for r in map(json.loads, self.path.read_text().splitlines())
                if all(r.get(k) == v for k, v in match.items())]


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "repo" / "results" / "registry.jsonl")
    return Reg(tmp_path / "repo")


def make_look(LS, reg: Reg, *, real: bool, freeze=None, table=None, pin_sha=None):
    """Claim, seal and score a synthetic look with the look's own functions; on a real look, registry rows as the
    look writes them (claim, seal, scores via build_registration) and, if ``pin_sha``, a pin row before the claim."""
    freeze = freeze or _freeze(real)
    root = LK.ROOT if real else f"{LK.DRYRUN_ROOT}/lbl"
    cells = LS.REAL_CELLS if real else LS.DRY_CELLS
    exp = LK.experiment(LOOK, freeze["data_version"])
    if pin_sha:
        reg.log(ts=T_PIN, experiment="orbit_round3/m2s_wb_sensitivity_pin", metric="script_sha256_pinned",
                value=1.0, extra={"sha256": pin_sha, "candidate_sha256": CAND})
    LK.claim(LOOK, freeze, root=root, register=False)
    if real:
        reg.log(ts=T_CLAIM, workstream=LK.WORKSTREAM, experiment=exp, model="orbit_v2_test_look",
                metric="look_claimed", value=1.0, extra={"freeze_sha256": freeze["_sha256"]})
    pred_dir = LK.look_dir(LOOK, root) / "predictions"
    pred_dir.mkdir(parents=True)
    (table if table is not None else _table()).to_parquet(pred_dir / f"cell_{cells['lake']}.parquet", index=False)
    rec = LK.seal_predictions(LOOK, pred_dir, root, freeze=freeze, required=LK.sealed_columns(freeze["sealed_models"]),
                              register=False)
    if real:
        reg.log(workstream=LK.WORKSTREAM, experiment=exp, model="orbit_v2_test_look", metric="predictions_sealed",
                value=1.0, extra={"freeze_sha256": freeze["_sha256"], "sha256sums": rec["sha256sums"]})
    d = LK.check_sealed(LOOK, root)
    res = LS.score(d, freeze, cells, B)
    if not real:
        res["summary"].update(dry_run="lbl", assumed=[])
    out_dir = LK.look_dir(LOOK, root) / "scores"
    lreg = LS.build_registration(res, freeze, cells, out_dir)
    res["summary"]["n_skipped_cells"] = len(lreg.skips)
    LS.write_scores(res, out_dir)
    n_rows = lreg.write(reg.log, model="orbit_v2_test_look", split=f"{LOOK} scoring") if real else 0
    LK.mark_scored(LOOK, {**res["summary"], "n_registry_rows": n_rows, "scores": str(out_dir)}, root)
    return freeze, LK.look_dir(LOOK, root)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _real(W, reg, freeze, monkeypatch, **kw):
    monkeypatch.setattr(CL, "N_BOOT", B)          # the real path insists on CL.N_BOOT; the synthetic look uses B
    return W.run(freeze=freeze, n_boot=B, register=True, log=reg.log, own_path=SCRIPT, **kw)


# ------------------------------------------------------------------------------------- water-body vs role-block unit
def test_water_body_unit_is_the_look_function_on_the_look_rows_with_waterbody_groups_and_seed_1(W, LS, sandbox,
                                                                                               tmp_path):
    freeze, look = make_look(LS, sandbox, real=False)
    res = W.run(freeze=freeze, n_boot=B, out=tmp_path / "out", dry_label="lbl", assumed=[], own_path=SCRIPT)
    assert res["n_written"] == 0 and res["n_reproduced_pairs"] == 64 and sandbox.rows() == []
    p = pd.read_csv(tmp_path / "out" / "pairs.csv")
    lake = pd.read_parquet(look / "predictions" / "cell_valxany_lake.parquet")
    assert len(p) == 64 and set(p.family) == {"H1-S", "H2-S", "small_lakes"}
    for r in p.sample(6, random_state=0).itertuples():
        g = CL.endpoint_rows(lake, r.target, CL.FAMILIES[r.family]["stratum"])
        ok = np.isfinite(g[[r.arm, *CL.member_names(r.arm, 3)["units"], *CL.member_names(r.arm, 3)["networks"],
                            *[CL.cmp_col(c) for c in CL.FAMILIES[r.family]["comparators"]]]].to_numpy(float)).all(1)
        h = g[ok]
        args = (h["y"].to_numpy(), h[r.arm].to_numpy(), h[CL.cmp_col(r.comparator)].to_numpy())
        wb = CL.paired(*args, h["waterbody"].to_numpy(), B, 1)
        rb = CL.paired(*args, h["block"].to_numpy(), B, CL.SEED)
        assert (r.wb_ci_low, r.wb_ci_high, r.wb_p_value) == pytest.approx((wb["ci_low"], wb["ci_high"], wb["p_value"]),
                                                                          abs=1e-12)
        assert (r.ci_low, r.ci_high, r.p_value) == pytest.approx((rb["ci_low"], rb["ci_high"], rb["p_value"]), abs=1e-12)
        assert r.wb_diff == pytest.approx(r.diff, abs=1e-12) and r.n == len(h)
        assert r.n_blocks == h["block"].nunique() and r.n_waterbodies == h["waterbody"].nunique()
    assert (p.n_waterbodies > p.n_blocks).all()                      # 40 water bodies vs 24 blocks
    assert ((p.wb_ci_low != p.ci_low) | (p.wb_ci_high != p.ci_high)).all()
    o20 = pd.read_csv(tmp_path / "out" / "o20.csv")
    assert set(zip(o20.arm, o20.n_frozen, o20.n_scored)) == {("v1", 3, 3), ("v2", 3, 3)}


# ------------------------------------------------------------------------------------------------ reproduction
def test_reproduction_refuses_a_score_that_is_not_the_looks(W, LS, sandbox, tmp_path):
    freeze, look = make_look(LS, sandbox, real=False)
    ep = look / "scores" / "endpoints.csv"
    good = ep.read_bytes()
    t = pd.read_csv(ep, float_precision="round_trip")
    t.loc[(t.analysis == "primary") & (t.family == "H2-S"), "p_value"] += 1e-7          # beyond 1e-9
    t.to_csv(ep, index=False)
    with pytest.raises(W.SensitivityError, match="p_value differs"):
        W.run(freeze=freeze, n_boot=B, out=tmp_path / "o1", dry_label="lbl", assumed=[], own_path=SCRIPT)
    ep.write_bytes(good)
    with pytest.raises(W.SensitivityError, match="differs from the look"):            # other draws: other CIs
        W.run(freeze=freeze, n_boot=B + 1, out=tmp_path / "o2", dry_label="lbl", assumed=[], own_path=SCRIPT)
    t = pd.read_csv(ep, float_precision="round_trip")
    t = t[~((t.analysis == "primary") & (t.family == "small_lakes") & (t.comparator == "knn"))]
    t.to_csv(ep, index=False)
    with pytest.raises(W.SensitivityError, match="pairs differ"):
        W.run(freeze=freeze, n_boot=B, out=tmp_path / "o3", dry_label="lbl", assumed=[], own_path=SCRIPT)
    assert not any((tmp_path / o).exists() for o in ("o1", "o2", "o3"))
    ep.write_bytes(good)
    W.run(freeze=freeze, n_boot=B, out=tmp_path / "o4", dry_label="lbl", assumed=[], own_path=SCRIPT)


def test_reproduction_refuses_a_registered_row_that_differs(W, LS, sandbox, monkeypatch):
    freeze, look = make_look(LS, sandbox, real=True, pin_sha=_sha(SCRIPT))
    rows = sandbox.path.read_text().splitlines()
    for i, line in enumerate(rows):
        r = json.loads(line)
        if r.get("metric") == "mdsa_diff_vs_knn" and "(primary: " in r["split"] and r["target"] == "chla":
            r["ci_low"] += 1e-6
            rows[i] = json.dumps(r)
            break
    sandbox.path.write_text("\n".join(rows) + "\n")
    with pytest.raises(W.SensitivityError, match="registered row differs"):
        _real(W, sandbox, freeze, monkeypatch)
    assert not (look / "wbsens").exists() and not sandbox.rows(experiment="orbit_TEST_S_wbtest_wbsens")


# ------------------------------------------------------------------------------------------------------- seal
def test_a_modified_removed_or_unsealed_prediction_file_is_refused(W, LS, sandbox, tmp_path):
    freeze, look = make_look(LS, sandbox, real=False)
    req = LK.sealed_columns(SM)
    W.verify_seal(look, req)                                                  # intact
    with pytest.raises(W.SensitivityError, match="required columns"):
        W.verify_seal(look, req[:-1])
    extra = look / "predictions" / "cell_extra.parquet"
    extra.write_bytes(b"x")
    with pytest.raises(W.SensitivityError, match="unsealed"):
        W.verify_seal(look, req)
    extra.unlink()
    f = look / "predictions" / "cell_valxany_lake.parquet"
    good = f.read_bytes()
    os.chmod(f, 0o644)
    f.write_bytes(good + b"\0")
    with pytest.raises(W.SensitivityError, match="modified"):
        W.verify_seal(look, req)
    with pytest.raises(W.SensitivityError, match="modified"):
        W.run(freeze=freeze, n_boot=B, out=tmp_path / "o", dry_label="lbl", assumed=[], own_path=SCRIPT)
    f.write_bytes(good)
    sums = look / "predictions" / "SHA256SUMS"
    os.chmod(sums, 0o644)
    sums.write_text(sums.read_text().replace(_sha(f)[:8], "00000000", 1))
    with pytest.raises(W.SensitivityError, match="SHA256SUMS"):
        W.verify_seal(look, req)
    assert not (tmp_path / "o").exists()


def test_the_parsed_table_is_the_hashed_bytes(W, LS, sandbox):
    _, look = make_look(LS, sandbox, real=False)
    d, _, listed = W.verify_seal(look, LK.sealed_columns(SM))
    W.read_sealed_table(d, "cell_valxany_lake.parquet", listed)
    with pytest.raises(W.SensitivityError, match="modified"):
        W.read_sealed_table(d, "cell_valxany_lake.parquet", {**listed, "cell_valxany_lake.parquet": "0" * 64})
    with pytest.raises(W.SensitivityError, match="not among"):
        W.read_sealed_table(d, "cell_other.parquet", listed)


# ---------------------------------------------------------------------------------------------- pin before claim
def test_the_pin_must_precede_the_claim(W, sandbox):
    exp = "orbit_TEST_S_v"

    def rows(*rs):
        sandbox.path.write_text("".join(json.dumps(r) + "\n" for r in rs))

    pin = lambda ts, sha="a" * 64, cand=CAND: {"id": "p1", "experiment": W.PIN_EXPERIMENT, "timestamp": ts,
                                               "extra": {"sha256": sha, "candidate_sha256": cand}}
    claim = {"id": "c1", "experiment": exp, "metric": "look_claimed", "timestamp": T_CLAIM}
    rows(pin(T_PIN), claim)
    assert W.require_pinned_before_claim("a" * 64, exp, CAND)["pin_row"] == "p1"
    rows(pin("2026-12-14T12:00:00+00:00"), claim)
    with pytest.raises(W.SensitivityError, match="not before the claim"):
        W.require_pinned_before_claim("a" * 64, exp, CAND)
    rows(pin(T_CLAIM), claim)                                                   # same second: not before
    with pytest.raises(W.SensitivityError, match="not before the claim"):
        W.require_pinned_before_claim("a" * 64, exp, CAND)
    rows(pin(T_PIN, sha="b" * 64), claim)
    with pytest.raises(W.SensitivityError, match="not pinned"):
        W.require_pinned_before_claim("a" * 64, exp, CAND)
    rows(pin(T_PIN, cand="d" * 64), claim)
    with pytest.raises(W.SensitivityError, match="not pinned"):
        W.require_pinned_before_claim("a" * 64, exp, CAND)
    rows(pin(T_PIN), claim, {**claim, "id": "c2"})
    with pytest.raises(W.SensitivityError, match="look_claimed rows"):
        W.require_pinned_before_claim("a" * 64, exp, CAND)


def test_a_real_run_without_the_pin_or_with_a_late_pin_is_refused(W, LS, sandbox, monkeypatch):
    freeze, look = make_look(LS, sandbox, real=True)                          # no pin row
    with pytest.raises(W.SensitivityError, match="not pinned"):
        _real(W, sandbox, freeze, monkeypatch)
    sandbox.log(ts="2026-12-14T12:00:00+00:00", experiment=W.PIN_EXPERIMENT, metric="script_sha256_pinned", value=1.0,
                extra={"sha256": _sha(SCRIPT), "candidate_sha256": CAND})
    with pytest.raises(W.SensitivityError, match="not before the claim"):
        _real(W, sandbox, freeze, monkeypatch)
    assert not (look / W.LOCK).exists() and not (look / "wbsens").exists()


# ----------------------------------------------------------------------------------------- run once + E1 skip row
def test_a_real_run_registers_once_with_one_skip_row_and_never_again(W, LS, sandbox, monkeypatch, capsys):
    freeze, look = make_look(LS, sandbox, real=True, pin_sha=_sha(SCRIPT))
    exp = "orbit_TEST_S_wbtest_wbsens"
    res = _real(W, sandbox, freeze, monkeypatch)
    rows = sandbox.rows(experiment=exp)
    assert res["n_written"] == len(rows) > 1 and res["n_reproduced_pairs"] == 64
    skip = [r for r in rows if r["metric"] == LX.SKIP_METRIC]
    assert len(skip) == 1 and skip[0]["value"] == 3.0 == len(skip[0]["extra"]["skipped"])
    assert {s["kind"] for s in skip[0]["extra"]["skipped"]} == {"no_sentinel_claim"}           # Track N, 3 targets
    assert all(np.isfinite([r["value"]] + [r[k] for k in ("ci_low", "ci_high") if r.get(k) is not None]).all()
               for r in rows)
    assert "NaN" not in sandbox.path.read_text().split(exp, 1)[1]
    wb = [r for r in rows if r["metric"].endswith("_wbci")]
    assert len(wb) == 64 and all(r["config"]["freeze_sha256"] == REAL_SHA for r in rows)
    assert (look / W.MARKER).is_file() and not (look / W.LOCK).exists()
    assert "reproduction check: PASSED" in capsys.readouterr().out
    n = len(sandbox.rows())
    with pytest.raises(W.SensitivityError, match="runs once"):              # registry rows, marker, out folder
        _real(W, sandbox, freeze, monkeypatch)
    os.chmod(look / W.MARKER, 0o644)
    (look / W.MARKER).unlink()
    os.rename(look / "wbsens", look / "wbsens_moved")
    with pytest.raises(W.SensitivityError, match="runs once"):              # registry rows alone
        _real(W, sandbox, freeze, monkeypatch)
    assert len(sandbox.rows()) == n


def test_a_held_lock_or_a_marker_alone_refuses_the_run(W, LS, sandbox, monkeypatch):
    freeze, look = make_look(LS, sandbox, real=True, pin_sha=_sha(SCRIPT))
    (look / W.LOCK).write_text("{}")
    with pytest.raises(W.SensitivityError, match="exists"):
        _real(W, sandbox, freeze, monkeypatch)
    (look / W.LOCK).unlink()
    (look / W.MARKER).write_text("{}")
    with pytest.raises(W.SensitivityError, match="runs once"):
        _real(W, sandbox, freeze, monkeypatch)
    assert not sandbox.rows(experiment="orbit_TEST_S_wbtest_wbsens")


def test_a_real_run_refuses_a_look_not_scored_under_this_freeze(W, LS, sandbox, monkeypatch):
    freeze, _ = make_look(LS, sandbox, real=True, pin_sha=_sha(SCRIPT))
    with pytest.raises(W.SensitivityError, match="another freeze"):
        _real(W, sandbox, {**freeze, "_sha256": "e" * 64}, monkeypatch)
    monkeypatch.setattr(CL, "N_BOOT", 2000)
    with pytest.raises(W.SensitivityError, match="B = "):
        W.run(freeze=freeze, n_boot=B, register=True, log=sandbox.log, own_path=SCRIPT)    # the look used B = 30
    with pytest.raises(W.SensitivityError, match="never registers"):
        W.run(freeze=freeze, n_boot=B, dry_label="lbl", register=True, log=sandbox.log, own_path=SCRIPT)


def test_e1_a_non_finite_water_body_value_is_a_declared_skip_not_a_row(W, LS, sandbox, tmp_path):
    freeze, look = make_look(LS, sandbox, real=False)
    lake = pd.read_parquet(look / "predictions" / "cell_valxany_lake.parquet")
    res = W.analyse(lake, freeze, n_boot=B)
    i = res["pairs"].index[(res["pairs"].family == "H1-S") & (res["pairs"].comparator == "gbm")]
    res["pairs"].loc[i[0], "wb_ci_low"] = np.nan
    res["pairs"].loc[i[1], "wb_p_value"] = np.nan
    reg = W.plan(res, common={"workstream": "w", "experiment": "x_wbsens"}, extra={},
                 split_of=lambda f: f"s {f}", n_boot=B)
    W.validate(reg)
    kinds = [s["kind"] for s in reg.skips]
    assert kinds.count("wb_comparison_undefined") == 2 and kinds.count("no_sentinel_claim") == 3
    assert sum(r["metric"].endswith("_wbci") for r in reg.rows) == 62
    got = []
    assert reg.write(lambda **k: got.append(k), model="m", split="s") == len(got)
    assert sum(r["metric"] == LX.SKIP_METRIC for r in got) == 1 and got[-1]["value"] == 5.0
    with pytest.raises(LX.LookRuleError):
        reg.write(lambda **k: got.append(k), model="m", split="s")


# ---------------------------------------------------------------------------------------------- Holm divisors
def test_holm_uses_each_familys_fixed_divisor_under_both_units(W):
    def e(p_rb, p_wb, conf=True, diffs=(-1.0, -1.0, -1.0, -1.0)):
        pairs = lambda p: {c: {"p_value": p, "diff": d} for c, d in zip(CL.BASE_COMPARATORS, diffs)}
        fav = all(d < 0 for d in diffs)
        return {"confirmatory": conf,
                "roleblock": {"p_counted": p_rb if fav else 1.0, "pairs": pairs(p_rb)},
                "waterbody": {"p_counted": p_wb if fav else 1.0, "pairs": pairs(p_wb)}}

    ends = {("H1-S", "chla", "v1"): e(0.010, 0.020), ("H1-S", "chla", "v2"): e(0.030, 0.400),
            ("H2-S", "secchi", "v1"): e(0.004, 0.004), ("H2-S", "tss", "v2"): e(0.001, 0.009, conf=False),
            ("small_lakes", "chla", "v1"): e(0.001, 0.001, diffs=(-1, -1, 1, -1))}
    h1 = W.family_holm(ends, "H1-S", "roleblock")
    assert h1["chla", "v1"]["p_holm"] == pytest.approx(0.020) and h1["chla", "v2"]["p_holm"] == pytest.approx(0.030)
    assert W.family_holm(ends, "H1-S", "waterbody")["chla", "v2"]["p_holm"] == pytest.approx(0.400)
    h2 = W.family_holm(ends, "H2-S", "roleblock")                       # one confirmatory hypothesis, divisor 6
    assert set(h2) == {("secchi", "v1")} and h2["secchi", "v1"]["p_holm"] == pytest.approx(0.024)
    sl = W.family_holm(ends, "small_lakes", "waterbody")                 # K-1 elements, divisor 32
    assert len(sl) == 4 and sl["chla", "mdn_b", "v1"]["p_holm"] == pytest.approx(0.032)
    assert sl["chla", "knn", "v1"]["p"] == 1.0                           # a difference against the arm counts p = 1
    assert W.family_holm(ends, "TrackN", "roleblock") == {}


def test_holm_divisors_in_the_outputs_are_the_families(W, LS, sandbox, tmp_path):
    freeze, _ = make_look(LS, sandbox, real=False)
    W.run(freeze=freeze, n_boot=B, out=tmp_path / "o", dry_label="lbl", assumed=[], own_path=SCRIPT)
    h = pd.read_csv(tmp_path / "o" / "holm.csv")
    assert dict(zip(h.family, h.divisor)) == {"H1-S": 2, "H2-S": 6, "small_lakes": 32}
    for (f, u), g in h.groupby(["family", "unit"]):
        p = g.sort_values(["p"]).p.to_numpy()
        assert g.p_holm.min() == pytest.approx(min(1.0, CL.FAMILIES[f]["divisor"] * p[0]))
    assert set(map(tuple, h[["family", "target"]].drop_duplicates().values)) == {
        ("H1-S", "chla"), ("H2-S", "secchi"), ("H2-S", "tss"), ("small_lakes", "chla")}   # confirmatory only


# --------------------------------------------------------------------------------------------- O20 / Track N
def test_o20_a_missing_or_extra_member_column_is_refused(W):
    tab = _table(n=30)
    W.check_member_columns(tab, SM)
    with pytest.raises(W.SensitivityError, match="missing"):
        W.check_member_columns(tab.drop(columns=["v2@u1i2"]), SM)
    with pytest.raises(W.SensitivityError, match="missing"):
        W.check_member_columns(tab.drop(columns=["v1@s2"]), SM)
    with pytest.raises(W.SensitivityError, match="not in the freeze"):
        W.check_member_columns(tab.assign(**{"v1@s3": tab["v1"]}), SM)


def test_track_n_is_never_scored_for_an_arm(W):
    tab = _table(n=30)
    with pytest.raises(W.SensitivityError, match="Track N"):
        W.endpoints(tab, _status(), {**SM, "track_n": True}, n_boot=B)
    with pytest.raises(W.SensitivityError, match="Track N"):
        W.endpoints(tab, _status({("TrackN", "tp"): "confirmatory"}), SM, n_boot=B)


# ------------------------------------------------------------------------- registry state of the real look (W9, W10)
def test_w9_a_look_aborted_registry_row_alone_refuses_the_run(W, LS, sandbox, monkeypatch):
    freeze, look = make_look(LS, sandbox, real=True, pin_sha=_sha(SCRIPT))
    sandbox.log(workstream=LK.WORKSTREAM, experiment=LK.experiment(LOOK, freeze["data_version"]),
                model="orbit_v2_test_look", metric="look_aborted", value=1.0, extra={"freeze_sha256": REAL_SHA})
    assert not (look / "ABORTED.json").exists()                   # the registry row is the only sign
    with pytest.raises(W.SensitivityError, match="the look was aborted"):
        _real(W, sandbox, freeze, monkeypatch)
    assert not (look / W.LOCK).exists() and not (look / "wbsens").exists()
    assert not sandbox.rows(experiment="orbit_TEST_S_wbtest_wbsens")


def test_w10_a_scoring_row_written_under_another_freeze_refuses_the_run(W, LS, sandbox, monkeypatch):
    freeze, look = make_look(LS, sandbox, real=True, pin_sha=_sha(SCRIPT))
    exp = LK.experiment(LOOK, freeze["data_version"])
    lines = sandbox.path.read_text().splitlines()
    for i, line in enumerate(lines):                              # one scoring row, any one, under another freeze
        r = json.loads(line)
        if r.get("experiment") == exp and r.get("metric") == "mdsa":
            r["config"] = {**(r.get("config") or {}), "freeze_sha256": "e" * 64}
            lines[i] = json.dumps(r)
            break
    else:
        raise AssertionError("no scoring row to alter")
    sandbox.path.write_text("\n".join(lines) + "\n")
    assert json.loads((look / "TEST_LOOK.json").read_text())["freeze_sha256"] == REAL_SHA   # markers still agree
    with pytest.raises(W.SensitivityError, match="scoring row was written under another freeze"):
        _real(W, sandbox, freeze, monkeypatch)
    assert not (look / W.LOCK).exists() and not (look / "wbsens").exists()
    assert not sandbox.rows(experiment="orbit_TEST_S_wbtest_wbsens")
