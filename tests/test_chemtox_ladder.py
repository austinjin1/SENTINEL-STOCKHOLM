"""Tests for P1 ChemTox-LADDER: interval semantics, the duration law, the losses, and S3.

Synthetic frames only — no project row is read, nothing is fitted on real data.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from sentinel.models.chemtox import ladder as L
from sentinel.models.chemtox import ladder_data as LD


# ============================================================ the interval construction

def _rows(spec, test_id="T1"):
    """spec: list of (endpoint, value, censor_kind or '').

    The frame carries the full stamped five-component cell key
    (test_id, effect_norm, measurement_norm, duration_h, conc1_type_norm), because
    ``build_intervals`` now refuses a frame that cannot form a same-test bracket rather than
    silently falling back to the superseded four-component key (re-review F2).
    """
    n = len(spec)
    return pd.DataFrame({
        "result_id": [str(i) for i in range(n)],
        "test_id": [test_id] * n,
        "test_cas": ["100"] * n,
        "latin_name": ["Danio rerio"] * n,
        "duration_h": [96.0] * n,
        "effect_norm": ["MOR"] * n,
        "measurement_norm": ["m"] * n,
        "conc1_type_norm": ["A"] * n,
        "endpoint_norm": [s[0] for s in spec],
        "log10_conc_mol_L": [s[1] for s in spec],
        "censored": [bool(s[2]) for s in spec],
        "censor_kind": [s[2] or None for s in spec],
    })


def test_noec_is_a_lower_bound_and_loec_an_upper_bound():
    iv = LD.build_intervals(_rows([("NOEC", -6.0, "")]), collapse_cells=False)
    assert iv.kind[0] == "lower" and iv.lo[0] == -6.0 and iv.hi[0] == math.inf
    iv = LD.build_intervals(_rows([("LOEC", -5.0, "")]), collapse_cells=False)
    assert iv.kind[0] == "upper" and iv.hi[0] == -5.0 and iv.lo[0] == -math.inf


def test_a_noec_loec_pair_collapses_to_ONE_two_sided_interval():
    """The whole of P1's novelty: two rows, one observation of one latent."""
    iv = LD.build_intervals(_rows([("NOEC", -6.0, ""), ("LOEC", -5.0, "")]))
    assert len(iv) == 1
    assert iv.kind[0] == "both"
    assert iv.lo[0] == -6.0 and iv.hi[0] == -5.0
    assert iv.report["two_sided_cells"] == 1
    assert iv.report["bound_rows_merged"] == 2


def test_the_tightest_bounds_win_within_a_cell():
    iv = LD.build_intervals(_rows([("NOEC", -7.0, ""), ("NOEC", -6.0, ""),
                                   ("LOEC", -5.0, ""), ("LOEC", -4.0, "")]))
    assert iv.lo[0] == -6.0          # largest NOEC
    assert iv.hi[0] == -5.0          # smallest LOEC


def test_an_inconsistent_bracket_is_widened_and_counted_not_silently_fixed():
    iv = LD.build_intervals(_rows([("NOEC", -4.0, ""), ("LOEC", -6.0, "")]))   # NOEC >= LOEC
    assert iv.report["inconsistent_brackets"] == 1
    assert iv.kind[0] == "lower" and iv.hi[0] == math.inf


def test_explicit_qualifiers_become_one_sided_intervals():
    iv = LD.build_intervals(_rows([("LC50", -3.0, "right")]), collapse_cells=False)
    assert iv.kind[0] == "lower" and iv.lo[0] == -3.0
    iv = LD.build_intervals(_rows([("LC50", -3.0, "left")]), collapse_cells=False)
    assert iv.kind[0] == "upper" and iv.hi[0] == -3.0


def test_matc_and_ec10_stay_exact_and_separate():
    iv = LD.build_intervals(_rows([("MATC", -5.5, ""), ("EC10", -5.8, "")]))
    assert len(iv) == 2
    assert set(iv.kind) == {"exact"}


def test_acute_and_chronic_families_are_labelled():
    iv = LD.build_intervals(_rows([("LC50", -3.0, ""), ("NOEC", -6.0, "")]))
    fam = dict(zip(iv.endpoint, iv.family))
    assert fam["LC50"] == "acute"
    assert "chronic" in set(iv.family)


def test_A0_drops_bound_only_observations():
    """A0 is the status quo: bound-only observations discarded.

    The MATC here is in its OWN test, so F3's supersession does not apply and the NOEC/LOEC pair
    survives as a bracket for the full construction to drop.
    """
    frame = pd.concat([_rows([("NOEC", -6.0, ""), ("LOEC", -5.0, "")], test_id="T1"),
                       _rows([("MATC", -5.5, "")], test_id="T2")], ignore_index=True)
    frame["result_id"] = [str(i) for i in range(len(frame))]
    full = LD.build_intervals(frame)
    a0 = LD.build_intervals(frame, exact_only=True)
    assert len(full) == 2 and len(a0) == 1
    assert a0.report["dropped_as_bound_only_A0"] == 1
    assert a0.censored_fraction() == 0.0


def test_the_censored_fraction_is_reported_and_is_the_68_percent_claim():
    """The censored fraction is what makes P1 worth trying at all, so it must be reported.

    The MATC is in its own test here: F3 makes a MATC inside its OWN cell's bracket supersede that
    bracket, which would otherwise leave this frame with one exact observation and a fraction of 0.
    """
    frame = pd.concat([_rows([("NOEC", -6.0, ""), ("LOEC", -5.0, "")], test_id="T1"),
                       _rows([("MATC", -5.5, "")], test_id="T2")], ignore_index=True)
    frame["result_id"] = [str(i) for i in range(len(frame))]
    iv = LD.build_intervals(frame)
    assert 0.0 < iv.censored_fraction() < 1.0
    assert iv.report["censored_fraction"] == round(iv.censored_fraction(), 4)


def test_f3_matc_supersedes_its_own_cells_bracket_but_not_another_tests():
    """The scope of F3's supersession, asserted both ways."""
    same = _rows([("NOEC", -7.0, ""), ("LOEC", -5.0, ""), ("MATC", -6.0, "")], test_id="T1")
    iv_same = LD.build_intervals(same)
    assert iv_same.report["matc_superseded_its_bracket"] == 1
    assert len(iv_same) == 1 and iv_same.kind[0] == "exact"

    other = pd.concat([_rows([("NOEC", -7.0, ""), ("LOEC", -5.0, "")], test_id="T1"),
                       _rows([("MATC", -6.0, "")], test_id="T2")], ignore_index=True)
    other["result_id"] = [str(i) for i in range(len(other))]
    iv_other = LD.build_intervals(other)
    assert iv_other.report.get("matc_superseded_its_bracket", 0) == 0
    assert len(iv_other) == 2


def test_an_unknown_censor_kind_is_refused_not_guessed():
    bad = _rows([("LC50", -3.0, "approximately")])
    with pytest.raises(LD.LadderDataError, match="unknown censor_kind"):
        LD.build_intervals(bad)


def test_a_missing_target_is_refused():
    f = _rows([("NOEC", -6.0, "")])
    f.loc[0, "log10_conc_mol_L"] = np.nan
    with pytest.raises(LD.LadderDataError, match="no finite target"):
        LD.build_intervals(f)


# ============================================================ the duration law

def test_the_duration_law_is_monotone_non_increasing_and_matches_fp64():
    law = L.DurationLaw()
    theta_inf = torch.zeros(1)
    log_k_raw = torch.zeros(1)          # sigmoid(0) = 0.5 -> log_k = -3.0 -> k = exp(-3)
    k = math.exp(-8.0 + 10.0 * 0.5)
    prev = None
    for t in (1.0, 24.0, 48.0, 96.0, 168.0, 720.0, 2160.0, 26298.0):
        got = float(law(theta_inf, log_k_raw, torch.tensor([t]))[0])
        want = L.DurationLaw.reference_fp64(0.0, k, t)
        kt = k * t
        if 1e-7 <= kt <= 60.0:
            assert abs(got - want) < 2e-3, (t, got, want)
        if prev is not None:
            assert got <= prev + 1e-5, f"not monotone at t={t}"
        prev = got


def test_the_duration_law_never_returns_nan_over_a_wide_sweep():
    law = L.DurationLaw()
    g = torch.linspace(-6, 6, 25)
    for t in (1e-3, 1.0, 96.0, 26298.0):
        out = law(torch.zeros(25), g, torch.full((25,), float(t)))
        assert torch.isfinite(out).all(), t


# ============================================================ the losses

def _code(kinds):
    return torch.tensor([{"exact": 0, "lower": 1, "upper": 2, "both": 3}[k] for k in kinds])


def test_tobit_exact_term_is_the_gaussian_nll():
    mu = torch.tensor([0.0]); ls = torch.tensor([0.0]); lo = hi = torch.tensor([1.0])
    got = float(L.tobit_nll(mu, ls, lo, hi, _code(["exact"]), sigma_floor=0.0))
    sigma = math.log(2.0) ** 0 * (math.log(1 + math.exp(0.0)))   # softplus(0)
    want = 0.5 * (1.0 / sigma) ** 2 + math.log(sigma) + 0.5 * math.log(2 * math.pi)
    assert abs(got - want) < 1e-5


def test_tobit_censored_terms_reward_the_right_side():
    """A lower-bound observation must prefer mu ABOVE the bound, an upper-bound one below it."""
    ls = torch.tensor([0.0])
    lo = torch.tensor([0.0]); hi = torch.tensor([0.0])
    above = float(L.tobit_nll(torch.tensor([2.0]), ls, lo, hi, _code(["lower"])))
    below = float(L.tobit_nll(torch.tensor([-2.0]), ls, lo, hi, _code(["lower"])))
    assert above < below
    above = float(L.tobit_nll(torch.tensor([2.0]), ls, lo, hi, _code(["upper"])))
    below = float(L.tobit_nll(torch.tensor([-2.0]), ls, lo, hi, _code(["upper"])))
    assert below < above


def test_tobit_two_sided_term_is_minimised_inside_the_interval():
    ls = torch.tensor([0.0])
    lo, hi = torch.tensor([-1.0]), torch.tensor([1.0])
    inside = float(L.tobit_nll(torch.tensor([0.0]), ls, lo, hi, _code(["both"])))
    outside = float(L.tobit_nll(torch.tensor([5.0]), ls, lo, hi, _code(["both"])))
    assert inside < outside
    assert math.isfinite(inside) and math.isfinite(outside)


def test_the_tobit_gradient_does_not_vanish_on_a_confident_error():
    """The reason for log_ndtr: clamping the survival probability gives zero gradient here."""
    mu = torch.tensor([-12.0], requires_grad=True)
    ls = torch.tensor([0.0])
    lo = hi = torch.tensor([0.0])
    L.tobit_nll(mu, ls, lo, hi, _code(["lower"])).backward()
    assert mu.grad is not None and abs(float(mu.grad)) > 1e-4


def test_the_hinge_has_no_gradient_once_a_bound_is_satisfied():
    """A2's documented weakness, asserted so the contrast with A3 is in the tests."""
    mu = torch.tensor([5.0], requires_grad=True)
    lo = hi = torch.tensor([0.0])
    L.hinge_loss(mu, lo, hi, _code(["lower"])).backward()
    assert abs(float(mu.grad)) < 1e-8


# ============================================================ the net and its modes

def _net(mode, n=8):
    return L.LadderNet(L.LadderConfig(n_features=n, mode=mode, hidden=16, latent=8, depth=1))


@pytest.mark.parametrize("mode", L.MODES)
def test_every_mode_builds_and_produces_finite_output(mode):
    net = _net(mode)
    x = torch.randn(7, 8)
    t = torch.full((7,), 96.0)
    out = net(x, t, torch.zeros(7), torch.zeros(7))
    assert torch.isfinite(out["mu"]).all()
    assert torch.isfinite(out["log_sigma"]).all()


def test_acute_is_at_or_above_chronic_BY_CONSTRUCTION_in_A3():
    net = _net("A3")
    x = torch.randn(64, 8)
    t = torch.full((64,), 96.0)
    out = net(x, t, torch.ones(64), torch.zeros(64))
    assert net.ordering_holds(out)
    assert torch.all(out["mu_acute"] >= out["theta"] - 1e-5)


def test_A4_uses_a_separate_acute_head_so_the_ordering_CAN_be_violated():
    """The contrast the ablation measures: A4 is TRIDENT-2's penalty form."""
    net = _net("A4")
    assert hasattr(net, "acute_head")
    net3 = _net("A3")
    assert not hasattr(net3, "acute_head")


def test_A1_has_no_latent_or_duration_law_path():
    net = _net("A1")
    out = net(torch.randn(5, 8), torch.full((5,), 96.0), torch.zeros(5), torch.zeros(5))
    assert "theta" not in out            # the published point form


def test_the_grid_is_deterministic_and_the_default_is_index_0():
    g1, g2 = L.grid(16), L.grid(16)
    assert g1 == g2
    assert g1[0] == {}
    assert len({tuple(sorted(d.items())) for d in g1}) == 16


def test_a_bad_mode_is_refused():
    with pytest.raises(L.LadderError):
        L.LadderConfig(n_features=4, mode="A9")


# ============================================================ S3 isolation

def _universe():
    return pd.DataFrame({
        "result_id": [str(i) for i in range(20)],
        "test_cas": ["1"] * 10 + ["2"] * 10,
        "latin_name": ["a"] * 5 + ["b"] * 5 + ["c"] * 5 + ["d"] * 5,
        "holdout_unit": [1] * 10 + [2] * 10,
        "duration_h": [96.0] * 20,
    })


def test_s3_isolation_raises_when_a_block_id_is_in_the_fit_rows(tmp_path):
    u = _universe()
    nat = u[u.holdout_unit == 2][["result_id", "holdout_unit", "latin_name"]]
    p_nat, p_bal = tmp_path / "nat.parquet", tmp_path / "bal.parquet"
    nat.to_parquet(p_nat, index=False)
    nat.head(3).to_parquet(p_bal, index=False)
    with pytest.raises(LD.LadderDataError, match="S3 violation"):
        LD.assert_track_isolation(u, "T7", natural_block=p_nat, balanced_block=p_bal)
    clean = u[u.holdout_unit == 1]
    LD.assert_track_isolation(clean, "T7", natural_block=p_nat, balanced_block=p_bal)


def test_a_block_carrying_a_target_column_is_refused(tmp_path):
    bad = pd.DataFrame({"result_id": ["1"], "holdout_unit": [1], "latin_name": ["a"],
                        "log10_conc_mol_L": [-5.0]})
    p = tmp_path / "bad.parquet"
    bad.to_parquet(p, index=False)
    with pytest.raises(LD.LadderDataError, match="label-free"):
        LD.block_ids(p)


def test_training_side_removes_whole_units_on_T7_and_whole_species_on_T8(tmp_path):
    u = _universe()
    nat = u[u.holdout_unit == 2][["result_id", "holdout_unit", "latin_name"]]
    p_nat, p_bal = tmp_path / "n.parquet", tmp_path / "b.parquet"
    nat.to_parquet(p_nat, index=False)
    nat.head(2).to_parquet(p_bal, index=False)
    tr, rep = LD.training_side(u, "T7", natural_block=p_nat, balanced_block=p_bal)
    assert set(tr.holdout_unit) == {1} and rep["excluded_by"] == "holdout_unit"
    tr8, rep8 = LD.training_side(u, "T8", natural_block=p_nat, balanced_block=p_bal)
    assert not (set(tr8.latin_name) & {"c", "d"}) and rep8["excluded_by"] == "latin_name"


# ============================================================ R1: the block_safe guard

def test_block_safe_is_on_by_default_and_refuses_the_look_purpose(monkeypatch, tmp_path):
    """R1, mandatory: block rows must not be reachable in development, and 'look' needs the flag.

    The first bracket computation read block label values as per-cell max/min aggregates, which A2
    forbids. This guard is what makes that unreachable by default.
    """
    calls = {}

    def fake_build(include_censored=False):
        f = pd.DataFrame({
            "result_id": ["1", "2", "3"], "test_cas": ["c"] * 3, "latin_name": ["a"] * 3,
            "holdout_unit": [1, 1, 2], "duration_h": [96.0] * 3,
            "endpoint_norm": ["LC50"] * 3, "censored": [False] * 3, "censor_kind": [None] * 3,
            "effect_norm": ["MOR"] * 3, "genus": ["g"] * 3,
        })
        return f, {"universe_rows": 3}

    def fake_units(frame, cutoff=0.4):
        return frame, {"n_units": 2}

    import sentinel.models.chemtox.round3 as R3mod
    monkeypatch.setattr(R3mod, "build_universe", fake_build)
    monkeypatch.setattr(R3mod, "assign_units", fake_units)

    tgt = tmp_path / "t.parquet"
    pd.DataFrame({"result_id": ["1", "2", "3"],
                  "log10_conc_mol_L": [-5.0, -6.0, -7.0]}).to_parquet(tgt, index=False)
    real_read = pd.read_parquet

    def fake_read(path, *a, **k):
        if str(path).endswith("ecotox_aquatic.parquet"):
            return real_read(tgt)
        return real_read(path, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", fake_read)
    monkeypatch.setattr(LD, "BLOCK_PATHS", ())           # no frozen block on disk in this test

    out, rep = LD.round3_universe(include_censored=False)
    assert rep["block_safe"] is True and rep["purpose"] == "development"
    assert "block_safe_removal" in rep
    calls["ok"] = True

    with pytest.raises(LD.LadderDataError, match="purpose='look'"):
        LD.round3_universe(include_censored=False, block_safe=True, purpose="look")
    with pytest.raises(LD.LadderDataError, match="refused unless purpose"):
        LD.round3_universe(include_censored=False, block_safe=False)
    assert calls["ok"]


def test_drop_block_rows_removes_exactly_the_block_ids(tmp_path, monkeypatch):
    frame = pd.DataFrame({"result_id": ["1", "2", "3", "4"]})
    blk = tmp_path / "b.parquet"
    pd.DataFrame({"result_id": ["2", "4"], "holdout_unit": [1, 1],
                  "latin_name": ["a", "a"]}).to_parquet(blk, index=False)
    monkeypatch.setattr(LD, "BLOCK_PATHS", (str(blk),))
    out, rep = LD.drop_block_rows(frame)
    assert set(out.result_id) == {"1", "3"}
    assert rep["rows_removed"] == 2 and rep["block_ids"] == 2


# ======================================= the vectorised collapse must be SPEED ONLY

def _reference_collapse(f, rep):
    """The original per-group Python loop, kept here as the reference the fast path must match."""
    import numpy as _np
    exact = f[f["_kind"] == "exact"].copy()
    bounds = f[f["_kind"] != "exact"].copy()
    merged_rows, n_both = [], 0
    for _cell, g in bounds.groupby("_cell", sort=True):
        lo_vals = g.loc[g["_kind"] == "lower", "_lo"]
        hi_vals = g.loc[g["_kind"] == "upper", "_hi"]
        lo = float(lo_vals.max()) if len(lo_vals) else -_np.inf
        hi = float(hi_vals.min()) if len(hi_vals) else _np.inf
        if _np.isfinite(lo) and _np.isfinite(hi) and lo >= hi:
            rep["inconsistent_brackets"] = rep.get("inconsistent_brackets", 0) + 1
            hi = _np.inf
        if _np.isfinite(lo) and _np.isfinite(hi):
            k, n_both = "both", n_both + 1
        elif _np.isfinite(lo):
            k = "lower"
        else:
            k = "upper"
        row = g.iloc[0].copy()
        row["_lo"], row["_hi"], row["_kind"] = lo, hi, k
        row["_n_rows_merged"] = int(len(g))
        merged_rows.append(row)
    rep["two_sided_cells"] = n_both
    merged = pd.DataFrame(merged_rows) if merged_rows else bounds.iloc[0:0].copy()
    exact["_n_rows_merged"] = 1
    return pd.concat([exact, merged], ignore_index=True)


def test_vectorised_collapse_matches_the_reference_loop():
    """A 'speed only' change has to be proved to be speed only, on every bound pattern."""
    rng = np.random.default_rng(7)
    eps, vals, cas, dur = [], [], [], []
    # 300 cells covering: lower only, upper only, consistent bracket, inconsistent bracket,
    # several bounds per side, and exact rows mixed in
    for i in range(300):
        pattern = i % 6
        n = int(rng.integers(1, 4))
        for _ in range(n):
            if pattern == 0:
                eps.append("NOEC"); vals.append(float(rng.normal(-6, 1)))
            elif pattern == 1:
                eps.append("LOEC"); vals.append(float(rng.normal(-5, 1)))
            elif pattern == 2:
                eps.append("NOEC"); vals.append(-7.0); cas.append(str(i)); dur.append(96.0)
                eps.append("LOEC"); vals.append(-5.0)
            elif pattern == 3:
                eps.append("NOEC"); vals.append(-4.0); cas.append(str(i)); dur.append(96.0)
                eps.append("LOEC"); vals.append(-6.0)          # inconsistent
            elif pattern == 4:
                eps.append("MATC"); vals.append(float(rng.normal(-5.5, 1)))
            else:
                eps.append("NOEL"); vals.append(-6.5); cas.append(str(i)); dur.append(96.0)
                eps.append("LOEL"); vals.append(-5.5)
            cas.append(str(i)); dur.append(96.0)
    n = len(eps)
    frame = pd.DataFrame({
        "result_id": [str(j) for j in range(n)],
        "test_id": ["T" + c for c in cas[:n]],          # one test per synthetic cell
        "test_cas": cas[:n], "latin_name": ["a"] * n, "duration_h": dur[:n],
        "effect_norm": ["MOR"] * n, "measurement_norm": ["m"] * n,
        "conc1_type_norm": ["A"] * n,
        "endpoint_norm": eps, "log10_conc_mol_L": vals,
        "censored": [False] * n, "censor_kind": [None] * n})

    fast = LD.build_intervals(frame)
    # rebuild the pre-collapse frame the reference needs
    pre = LD.build_intervals(frame, collapse_cells=False).frame.copy()
    key = [pre[c].astype(str) for c in LD.CELL_KEYS]
    pre = pre.assign(_cell=key[0].str.cat([k for k in key[1:]], sep="|"))
    ref_rep = {}
    ref = _reference_collapse(pre, ref_rep)

    assert len(fast) == len(ref)
    assert fast.report["two_sided_cells"] == ref_rep["two_sided_cells"]
    assert fast.report.get("inconsistent_brackets", 0) == ref_rep.get("inconsistent_brackets", 0)
    a = fast.frame.sort_values("result_id")[["result_id", "_lo", "_hi", "_kind",
                                             "_n_rows_merged"]].reset_index(drop=True)
    b = ref.sort_values("result_id")[["result_id", "_lo", "_hi", "_kind",
                                      "_n_rows_merged"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
