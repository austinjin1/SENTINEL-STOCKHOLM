# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""scripts/eval/orbitv2_conformal.py on synthetic rows and mixtures: water-body weighting, validation rows only,
the artefact format the look's ``interval_tables`` reads, the O33 turbidity class, and the quantiles being the
look's own. No cache, network, GPU, registry or file under the runs root is touched."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.orbit import conformal as CF
from sentinel.models.orbit import data as D
from sentinel.models.orbit_v2 import claims as CL
from sentinel.models.orbit_v2 import train as TR
from sentinel.models.orbit_v2 import units as U

REPO = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load("orbitv2_conformal_under_test", "scripts/eval/orbitv2_conformal.py")
LOOK = M.LOOK
QS = LOOK.INTERVAL_QS
T4 = list(D.TARGETS)


# ------------------------------------------------------------------------------------------------ synthetic

def frame(n=60, seed=0, role="val", tblock="val", turb_class="NTU", n_wb=12):
    rs = np.random.default_rng(seed)
    df = pd.DataFrame({
        "row_id": [f"r{seed}_{k}" for k in range(n)], "block": [f"b{k % 7}" for k in range(n)],
        "waterbody": [f"lake{k % n_wb}" for k in range(n)], "source": "wqp",
        "date": pd.Timestamp("2020-06-01") + pd.to_timedelta(np.arange(n), "D"),
        "added": np.zeros(n, bool), "role": role, "tblock": tblock, "protected": np.zeros(n, bool),
        "buffer_excluded": np.zeros(n, bool), "in_lake": np.ones(n, bool), "turbidity_unit_class": turb_class})
    for t in T4:
        df[t] = 10 ** rs.normal(0.5, 0.4, n)
    return df


def mixture(n, rs, k=3, t=4):
    w = rs.uniform(0.2, 1.0, (n, t, k))
    return (w / w.sum(-1, keepdims=True), rs.normal(0.5, 0.4, (n, t, k)), rs.uniform(0.05, 0.4, (n, t, k)))


def nets9(n, seed=1):
    rs = np.random.default_rng(seed)
    return {(u, i): mixture(n, rs) for u in TR.UNITS for i in TR.INITS}


def v1_fake(monkeypatch, n, n_ckpt=3, seed=2):
    """Replace v1's per-checkpoint mixture routine with fixed synthetic mixtures (keyed by checkpoint name)."""
    from sentinel.events import orbit as EO

    rs = np.random.default_rng(seed)
    mixes = {f"ck{s}": mixture(n, rs) for s in range(n_ckpt)}
    monkeypatch.setattr(EO, "satwq_mixture_embedding",
                        lambda ck, df, pix, device: (mixes[Path(ck[0]).name], None))
    return {"satwq_checkpoints": [f"/nonexistent/ck{s}" for s in range(n_ckpt)], "blend_with": None}, mixes


def preds_for(monkeypatch, df):
    spec, mixes = v1_fake(monkeypatch, len(df))
    nets = nets9(len(df))
    return {"v1": M.v1_columns(spec, df, {}, "cpu"), "v2": (T4, M.v2_columns(nets))}, mixes, nets


def tables_for(monkeypatch, df):
    preds, mixes, nets = preds_for(monkeypatch, df)
    feats = {"cidx": np.full((len(df), 2), -1)}
    return M.long_tables(df, feats, M.cell_masks(df), preds, None), mixes, nets


def score_tab(y_by_wb: dict, lo=-1.0, hi=1.0, target="chla", model="v1"):
    """A long-table stand-in: one row per (waterbody, y); every quantile column gives [lo, hi] at both levels."""
    rows = [{"waterbody": wb, "y": y} for wb, ys in y_by_wb.items() for y in ys]
    g = pd.DataFrame(rows)
    g["target"], g["block"], g["ntu_class"], g["small_lake"] = target, "b0", True, False
    for m in ("v1", "v2"):
        for q in QS:
            g[LOOK.qcol(m, q)] = lo if q < 0.5 else (hi if q > 0.5 else 0.0)
    return g


# ------------------------------------------------------------------------------------------------ tests

def test_the_look_and_v1_code_are_imported_not_copied():
    assert M.LOOK.TR.mixture_median is TR.mixture_median
    assert M.CF is CF and M.CAL_CELL == M.V1C.CAL_CELL
    assert M.CAL_CELL == {"chla": "valxval_lake", "secchi": "valxval_lake", "tss": "valxany_lake",
                          "turbidity": "valxany_lake"}
    assert tuple(QS) == tuple(M.V1C.QS) == (0.025, 0.16, 0.5, 0.84, 0.975)
    assert M.MODELS == ("v1", "v2")
    src = (REPO / "scripts/eval/orbitv2_conformal.py").read_text()
    assert "def wb_quantile" not in src and "def crossfit_intervals" not in src and "def mixture_median" not in src


def test_quantiles_equal_the_looks_quantile_function(monkeypatch):
    df = frame(25)
    preds, mixes, nets = preds_for(monkeypatch, df)
    # v2: the pooled mixture of 3 units x 3 inits = equal weight 1/9 on every network
    flat = tuple(np.concatenate([np.asarray(nets[k][j], float) / (9 if j == 0 else 1) for k in sorted(nets)], -1)
                 for j in range(3))
    for ref_mix in (U.arm_mixture(nets), flat):
        ref = TR.mixture_median(ref_mix, QS)
        for k, q in enumerate(QS):
            np.testing.assert_allclose(preds["v2"][1]["q"][q], ref[:, :, k], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(preds["v2"][1]["q"][0.5], preds["v2"][1]["v2"])
    # v1: the frozen ensemble = equal-weight concatenation of the per-checkpoint mixtures
    ens = tuple(np.concatenate([np.asarray(mixes[f"ck{s}"][j], float) / (3 if j == 0 else 1) for s in range(3)], -1)
                for j in range(3))
    ref = TR.mixture_median(ens, QS)
    for k, q in enumerate(QS):
        np.testing.assert_array_equal(preds["v1"]["q"][q], ref[:, :, k])
    # the long table carries exactly these numbers in the look's q|model|level columns
    tabs = M.long_tables(df, {"cidx": np.full((len(df), 1), -1)}, M.cell_masks(df), preds, None)
    tab = tabs["valxval_lake"]
    for j, t in enumerate(T4):
        g = tab[tab["target"] == t]
        for k, q in enumerate(QS):
            np.testing.assert_array_equal(g[LOOK.qcol("v1", q)].to_numpy(), ref[:, j, k])
            np.testing.assert_array_equal(g[LOOK.qcol("v2", q)].to_numpy(), preds["v2"][1]["q"][q][:, j])


def test_water_body_weighting():
    # one big lake (200 rows, all outside [-1, 1]) and 60 lakes with one row each, all inside
    g = score_tab({"big": [2.0] * 200, **{f"s{k}": [0.0] for k in range(60)}})
    tabs = {"valxval_lake": g, "valxany_lake": g}
    art, meta, _ = M.fit_offsets(tabs, models=("v1",), targets=("chla",))
    off = art["v1"]["chla"]
    s = CF.scores(g["y"].to_numpy(), -1.0, 1.0)
    for lvl, (lo, hi) in CF.LEVELS.items():
        assert off[lvl] == CF.wb_quantile(s, g["waterbody"].to_numpy(), 1 - (hi - lo))
        assert off[lvl] == pytest.approx(-1.0)                     # each lake weighs 1: the big lake is 1 of 61
        assert np.quantile(s, hi - lo) == pytest.approx(1.0)       # an unweighted quantile would be +1
    assert meta["v1/chla"]["n"] == 260 and meta["v1/chla"]["n_waterbodies"] == 61


def test_fit_uses_the_calibration_cell_of_each_target():
    a = score_tab({f"a{k}": [0.0] for k in range(20)}, target="chla")
    b = score_tab({f"b{k}": [3.0] for k in range(20)}, target="chla")
    for t in T4:
        art, meta, _ = M.fit_offsets({"valxval_lake": a.assign(target=t), "valxany_lake": b.assign(target=t)},
                                     models=("v1",), targets=(t,))
        expect = -1.0 if M.CAL_CELL[t] == "valxval_lake" else 2.0
        assert art["v1"][t]["68"] == pytest.approx(expect) and meta[f"v1/{t}"]["cell"] == M.CAL_CELL[t]


def test_only_validation_rows_are_accepted():
    ok = frame(10)
    M.require_validation(ok)
    for col, val in (("role", "test"), ("role", "train"), ("tblock", "test"), ("tblock", "archive"),
                     ("protected", True), ("buffer_excluded", True)):
        bad = ok.copy()
        bad.loc[3, col] = val
        with pytest.raises(M.ConformalError, match="non-validation"):
            M.require_validation(bad)
    with pytest.raises(M.ConformalError):
        M.require_validation(ok.drop(columns="role"))
    with pytest.raises(M.ConformalError):
        M.require_validation(ok.iloc[:0])


def test_load_rows_keeps_validation_rows_only(monkeypatch):
    df = pd.concat([frame(30, 0), frame(10, 1, role="train"), frame(10, 2, role="val", tblock="test"),
                    frame(10, 3, role="test", tblock="test")], ignore_index=True)
    df.loc[5, "buffer_excluded"] = True
    df.loc[6, "in_lake"] = False                                   # non-lake validation row: predicted, not fitted
    n = len(df)
    pix = {"x": np.arange(n)}
    feats = {"cidx": np.full((n, 1), -1)}
    base_masks = M.cell_masks(df)
    monkeypatch.setattr(M.PL, "load_dev", lambda v, s: (df, pix, {}, base_masks))
    monkeypatch.setattr(M.DM, "load", lambda base: (df, pix, feats, ("cmeta", "carr"), {"sha256": {}}))
    (sub, spix, sfeats, ctx), cells, _, rec = M.load_rows("base")
    assert set(sub["role"]) == {"val"} and set(sub["tblock"]) == {"val"}
    assert not sub["buffer_excluded"].any() and len(sub) == 29 and len(spix["x"]) == 29
    assert ctx == ("cmeta", "carr")
    assert cells["valxval_lake"].sum() == 28 and cells["valxany_lake"].sum() == 28
    # a protected row reaching the subset is refused
    df.loc[0, "protected"] = True
    with pytest.raises(M.ConformalError, match="protected"):
        M.load_rows("base")


def test_output_format_and_the_look_reads_it(monkeypatch, tmp_path):
    df = frame(80, n_wb=20)
    tabs, _, _ = tables_for(monkeypatch, df)
    art, meta, rows = M.fit_offsets(tabs)
    assert set(art) == {"v1", "v2"}
    for m in art:
        assert set(art[m]) == set(T4)
        for t in T4:
            assert set(art[m][t]) == set(CF.LEVELS) == {"68", "95"}
            assert all(isinstance(v, float) and np.isfinite(v) for v in art[m][t].values())
    f = tmp_path / M.OUT_NAME
    f.write_text(json.dumps(art, indent=1))
    back = json.loads(f.read_text())
    M.check_format(back)
    assert back == art
    # the look's interval_tables applies exactly these offsets
    tab = tabs["valxany_lake"]
    it = LOOK.interval_tables(tab, "valxany_lake", back)
    sc = it[it["kind"] == "split_conformal"]
    assert len(sc) == 2 * 2 * len(T4)
    for r in sc.itertuples():
        lo, hi = CF.LEVELS[r.level]
        g = CL.endpoint_rows(tab, r.target)
        ref = CL.interval_table(g, LOOK.qcol(r.model, lo), LOOK.qcol(r.model, hi), art[r.model][r.target][r.level])
        assert r.coverage == ref["coverage"] and r.n == ref["n"]
    # rejected shapes
    for bad in ({"v1": {"chla": {"68": 0.1, "95": 0.2, "n": 3}}}, {"v1": {"chla": {"68": None, "95": 0.2}}},
                {"v1": {"chla": {"68": float("nan"), "95": 0.2}}}, {"v1": {"chla": {"68": 0.1}}},
                {"cmp:mdn_b": {"chla": {"68": 0.1, "95": 0.2}}}, {"v1": {"chla_x": {"68": 0.1, "95": 0.2}}},
                {"offsets": {"v1": {}}}, {}):
        with pytest.raises(M.ConformalError):
            M.check_format(bad)


def test_too_few_rows_omits_the_target_never_null():
    g = score_tab({f"a{k}": [0.0] for k in range(M.MIN_ROWS - 1)})
    big = score_tab({f"a{k}": [0.0] for k in range(30)})
    art, meta, _ = M.fit_offsets({"valxval_lake": g, "valxany_lake": big.assign(target="tss")},
                                 models=("v1",), targets=("chla", "tss"))
    assert "chla" not in art["v1"] and "tss" in art["v1"]
    assert "no offset" in meta["v1/chla"]["status"]


def test_o33_turbidity_class(monkeypatch):
    classes = ["NTU", "unspecified", "FNU", "mixed"]
    df = frame(80, n_wb=20)
    df["turbidity_unit_class"] = [classes[k % 4] for k in range(len(df))]
    np.testing.assert_array_equal(LOOK.ntu_class(df), df["turbidity_unit_class"].isin(["NTU", "unspecified"]))
    assert tuple(D.TURBIDITY_FIT_CLASSES) == ("NTU", "unspecified")
    tabs, _, _ = tables_for(monkeypatch, df)
    for m in ("v1", "v2"):
        g = M.calibration_rows(tabs, m, "turbidity")
        cls = df.set_index("row_id").loc[g["row_id"], "turbidity_unit_class"]
        assert set(cls) == {"NTU", "unspecified"} and len(g) == 40
        # other targets are not filtered by the turbidity class
        assert len(M.calibration_rows(tabs, m, "tss")) == 80
    _, meta, _ = M.fit_offsets(tabs)
    assert meta["v1/turbidity"]["n"] == 40 and meta["v2/turbidity"]["n"] == 40
    # the dev table's class is used when the rows carry none (the look's rule)
    base = df.copy()
    nocls = df.drop(columns="turbidity_unit_class")
    np.testing.assert_array_equal(LOOK.ntu_class(nocls, base), LOOK.ntu_class(df))


def test_added_rows_do_not_calibrate(monkeypatch):
    df = frame(40, n_wb=10)
    df.loc[:4, "added"] = True                                    # no base-target row may come from an added row
    tabs, _, _ = tables_for(monkeypatch, df)
    g = M.calibration_rows(tabs, "v1", "chla")
    assert len(g) == 35 and not g["added"].any()


def test_prediction_table_is_the_looks_columns(monkeypatch):
    df = frame(30, n_wb=10)
    df.loc[:9, "tblock"] = "train"                                # valxany_lake only
    df.loc[3, "chla"] = np.nan                                    # no quantified label: not tabulated
    tabs, _, _ = tables_for(monkeypatch, df)
    pt = M.prediction_table(tabs)
    assert list(pt.columns[:4]) == ["row_id", "target", "v1", "v2"]
    assert set(pt.columns[4:]) == {LOOK.qcol(m, q) for m in ("v1", "v2") for q in QS}
    assert not pt.duplicated(["row_id", "target"]).any()
    assert len(pt) == 4 * 30 - 1
    big = tabs["valxany_lake"].set_index(["row_id", "target"])
    for c in pt.columns[2:]:
        np.testing.assert_array_equal(pt[c].to_numpy(), big.loc[list(zip(pt.row_id, pt.target)), c].to_numpy())
    inner = tabs["valxval_lake"]
    assert set(zip(inner.row_id, inner.target)) <= set(zip(pt.row_id, pt.target))
