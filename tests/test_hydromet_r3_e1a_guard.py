# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The E-1a guard and the C-2 fix (``sentinel.hydromet_sota.r3.e1a_guard``; lead rulings E-1a ``7cbcf71e0d7d`` and
C-2, 2026-12-08). Synthetic arrays only; CPU."""

import hashlib
import json

import numpy as np
import pytest
import torch

from sentinel.hydromet_sota import physics as PHQ
from sentinel.hydromet_sota.r3 import a2s as M
from sentinel.hydromet_sota.r3 import a2s_stable_c1 as S
from sentinel.hydromet_sota.r3 import e1a_guard as E
from sentinel.hydromet_sota.r3 import fast as FAST


def _batch(B=12, T=400, NS=40, lo=0.8, hi=1.25, seed=1):
    rs = np.random.default_rng(seed)
    doy = (np.arange(T) % 365) + 1
    f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    ta = f(10 + 10 * np.sin(2 * np.pi * doy / 365)[None, :] + rs.normal(0, 2, (B, T)))
    th = f(np.clip(np.exp(rs.normal(0, 0.1, (B, T))), lo, hi))
    return f(rs.normal(size=(B, NS))), ta, f(rs.uniform(4, 12, (B, T))), f(rs.uniform(0.3, 1.0, (B, T))), doy, th


def _same(a, b):
    return torch.equal(torch.nan_to_num(a, nan=-1.0), torch.nan_to_num(b, nan=-1.0))


def test_the_cap_is_the_exact_float32_us_maximum():
    assert E.F1_CAP == np.float32(5.047735691070557) and float(E.F1_CAP) == 5.047735691070557


def test_f1_is_bitwise_neutral_below_the_cap_and_caps_above_it_and_free_head_is_untouched():
    torch.manual_seed(0)
    z, ta, dr, cl, doy, th = _batch()
    for arm in ("c1", "free_head"):
        m = M.build(arm, n_static=40, config="B").eval()
        with torch.no_grad():
            ref = m(z, ta, dr, cl, doy, th)
            with E.installed():
                new = m(z, ta, dr, cl, doy, th)
        for k in ("tw", "amp", "dmax", "d7"):
            assert _same(ref[k], new[k]), (arm, k)                   # theta in [0.8, 1.25]: factor <= 1.6 < cap
    m = M.build("c1", n_static=40, config="B").eval()
    th_low = torch.full_like(th, 1e-3)
    with torch.no_grad():
        h = m.enc(z)
        p = m.params(h)
        p["a4"].fill_(2.0)
        base = torch.nn.functional.softplus(m.diel.w(h) + m.diel.b(torch.stack([dr, cl], dim=-1)).squeeze(-1))
        inv = torch.pow(th_low.clamp(1e-3, 1e3), -p["a4"][:, None])
        with E.installed():
            a, _ = m.diel(h, dr, cl, inv)
    assert float(inv.max()) > 1e5 and torch.equal(a, base * torch.tensor(E.F1_CAP))


def test_bound_outputs_is_neutral_below_the_bounds_counts_binds_and_keeps_nan_and_dtype():
    rs = np.random.default_rng(0)
    tw32 = rs.uniform(0, 30, (5, 50)).astype("float32")
    tw32[0, 0] = np.nan
    d7_64 = rs.uniform(0, 30, (5, 50))
    pred = {"tw": tw32, "d7": d7_64, "do_mean": rs.uniform(5, 9, (5, 50))}
    out, binds = E.bound_outputs(pred, D=42.302757263183594, T=36.32424163818359)
    assert binds == {"tw": 0, "d7": 0}
    assert out["tw"].dtype == np.float32 and out["d7"].dtype == np.float64
    assert out["tw"].tobytes() == tw32.tobytes() and out["d7"].tobytes() == d7_64.tobytes()
    assert out["do_mean"] is pred["do_mean"]
    hot = {"tw": np.array([[40.0, 10.0, np.nan]], "float32"), "dmax": np.array([[50.0, 41.0]], "float32"),
           "d7": np.array([[2559.0]], "float64")}
    out, binds = E.bound_outputs(hot, D=42.302757263183594, T=36.32424163818359)
    assert binds == {"tw": 1, "dmax": 1, "d7": 1}
    assert float(out["tw"][0, 0]) == float(np.float32(36.32424163818359)) and np.isnan(out["tw"][0, 2])
    assert float(out["d7"][0, 0]) == float(np.float32(42.302757263183594)) and float(out["dmax"][0, 1]) == 41.0


def test_c2_training_inside_fast_integrators_uses_the_stable_step_with_the_guard(monkeypatch):
    """Reviewer H2 / ruling C-2: the pinned runner trains inside r3.fast.fast_integrators. Under E.installed(), that
    must call the stable step and never the frozen one. Without the fix, it calls the frozen one."""
    calls = {"stable": 0, "frozen": 0}
    real_stable, real_frozen = S.simulate, PHQ.air2stream_q_simulate

    def spy_stable(*a, **k):
        calls["stable"] += 1
        return real_stable(*a, **k)

    def spy_frozen(*a, **k):
        calls["frozen"] += 1
        return real_frozen(*a, **k)

    monkeypatch.setattr(S, "simulate", spy_stable)
    monkeypatch.setattr(PHQ, "air2stream_q_simulate", spy_frozen)
    z, ta, dr, cl, doy, th = _batch(B=4, T=60)
    m = M.build("c1", n_static=40, config="B").train()
    with S.installed():                                    # the defect: stable installed, then the runner's context
        with FAST.fast_integrators(True):
            m(z, ta, dr, cl, doy, th)["tw"].sum().backward()
    assert calls == {"stable": 0, "frozen": 1}
    calls.update(stable=0, frozen=0)
    with E.installed():                                    # the fix
        with FAST.fast_integrators(True):
            m(z, ta, dr, cl, doy, th)["tw"].sum().backward()
    assert calls == {"stable": 1, "frozen": 0}


def test_installed_restores_everything_and_refuses_to_stack():
    assert M.DielHead.forward is E._FROZEN_DIEL_FORWARD and FAST.fast_integrators is E._FROZEN_FAST_INTEGRATORS
    with pytest.raises(KeyError):
        with E.installed():
            assert M.air2stream_q_simulate is S.simulate and M.DielHead.forward is E._diel_forward_capped
            raise KeyError("x")
    assert M.DielHead.forward is E._FROZEN_DIEL_FORWARD and FAST.fast_integrators is E._FROZEN_FAST_INTEGRATORS
    assert M.air2stream_q_simulate is S.FROZEN
    with E.installed():
        with pytest.raises(RuntimeError, match="refusing"):
            with E.installed():
                pass


def test_load_bounds_requires_one_current_row_with_an_intact_record(tmp_path):
    rec = tmp_path / "b.json"
    rec.write_text(json.dumps({"D": 42.302757263183594, "T": 36.32424163818359}))
    sha = hashlib.sha256(rec.read_bytes()).hexdigest()
    row = {"id": "b1", "experiment": E.BOUNDS_EXPERIMENT, "artifacts": [str(rec)], "extra": {"record_sha256": sha}}
    D, T, rid = E.load_bounds([row])
    assert (D, T, rid) == (np.float32(42.302757263183594), np.float32(36.32424163818359), "b1")
    with pytest.raises(RuntimeError, match="exactly 1"):
        E.load_bounds([row, {**row, "id": "b2"}])
    with pytest.raises(RuntimeError, match="exactly 1"):
        E.load_bounds([row, {"id": "t", "experiment": "x", "supersedes": "b1"}])
    rec.write_text(rec.read_text() + " ")
    with pytest.raises(RuntimeError, match="sha256"):
        E.load_bounds([row])


def _range_case():
    rs = np.random.default_rng(3)
    tw = rs.uniform(0, 30, (4, 40)).astype("float32")
    d7 = rs.uniform(0, 30, (4, 40)).astype("float32")
    tw[:, :5] = np.nan                                     # leading days of the windowed prediction
    d7[:, :11] = np.nan                                    # and d7's first days
    return {"tw": tw, "d7": d7}


def test_range_check_passes_a_clean_bounded_run():
    ordinary = _range_case()
    low = {k: v.copy() for k, v in ordinary.items()}
    low["tw"][:, 5:] += 30.0                               # the theta = 1e-3 run is hotter
    capped, binds = E.bound_outputs(low, D=42.302757263183594, T=36.32424163818359)
    chk = E.range_check(capped, ordinary, D=42.302757263183594, T=36.32424163818359)
    assert chk["pass"] and binds["tw"] > 0 and chk["tw"]["nan_mask_equals_ordinary"]


def test_range_check_fails_on_an_injected_nan_an_inf_or_a_value_above_its_bound():
    ordinary = _range_case()
    D, T = 42.302757263183594, 36.32424163818359
    nan = {k: v.copy() for k, v in ordinary.items()}
    nan["d7"][2, 30] = np.nan                              # a NaN where the ordinary run has a value
    capped, _ = E.bound_outputs(nan, D, T)
    chk = E.range_check(capped, ordinary, D, T)
    assert not chk["pass"] and not chk["d7"]["nan_mask_equals_ordinary"]
    inf = {k: v.copy() for k, v in ordinary.items()}
    inf["tw"][1, 20] = -np.inf                             # np.minimum keeps -inf: it must still fail
    capped, _ = E.bound_outputs(inf, D, T)
    chk = E.range_check(capped, ordinary, D, T)
    assert not chk["pass"] and chk["tw"]["inf_cells"] == 1
    hot = {k: v.copy() for k, v in ordinary.items()}
    hot["tw"][0, 10] = 99.0                                # not bounded: the bound check itself must fail
    chk = E.range_check(hot, ordinary, D, T)
    assert not chk["pass"] and not chk["tw"]["within_bound"]
