# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 18: fold-free Chronos-2 zero-shot per site. The lead's three required properties:
- (a) a site's predictions are identical whether predicted alone or within a fold run;
- (b) nothing fold-derived (normalisation, scale floors or membership) enters any input or target;
- (c) a fold's out-of-fold rows are exactly the per-site files filtered to the fold.

Synthetic data on the real `HXTensors` path with a fake pipeline whose output depends on its input; CPU."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from sentinel.models.sonde_r3 import chronos_h3 as C
from sentinel.models.sonde_r3.hx_data import HX_VARS, HXHourly, HXTensors
from sentinel.models.sonde_v2.nwp import F_IDX

REPO = Path(__file__).resolve().parents[1]
S, T = 3, 120
LEVELS21 = [0.01] + [round(0.05 * k, 2) for k in range(1, 20)] + [0.99]


def _driver():
    spec = importlib.util.spec_from_file_location("sonde_r3_cv", REPO / "scripts" / "train" / "sonde_r3_cv.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["sonde_r3_cv"] = m
    spec.loader.exec_module(m)
    return m


def _hxt(seed=0):
    r = np.random.default_rng(seed)
    V = len(HX_VARS)
    x = (10 + r.normal(size=(S, T * 24, V))).astype(np.float32)
    x[r.random(x.shape) < 0.2] = np.nan
    cm = (10 + r.normal(size=(S, V, 24, 12))).astype(np.float32)
    hx = HXHourly(d0=pd.Timestamp("2015-01-01"), T=T, x=x, clim_mean=cm, clim_sd=np.full_like(cm, 2.0),
                  ref_end_day=np.full((S, V), 20), has=np.ones(S, bool))
    dates = pd.date_range("2015-01-01", periods=T, freq="D")
    w = r.normal(size=(S, T, 6)).astype(np.float32)
    w[..., 1] += 15.0
    w[..., 3] = np.abs(w[..., 3]) * 100
    data = SimpleNamespace(cube=SimpleNamespace(sites=["A", "B", "C"], dates=dates), weather=w,
                           sites=["A", "B", "C"])
    h = HXTensors(SimpleNamespace(data=data), hx, np.array([40.0, 41.0, 42.0]), np.array([-90.0, -91.0, -92.0]), {})
    prod = np.zeros((S, T, 7, 5), np.float32)
    prod[..., F_IDX["tmax_c"]], prod[..., F_IDX["tmin_c"]], prod[..., F_IDX["srad_wm2"]] = 20.0, 8.0, 200.0
    h.set_raw_product("real", prod)
    return h


class InputPipe:
    """A fake Chronos-2 whose quantiles depend on its input: level × (1 + nanmean of each target row's context)."""
    quantiles = LEVELS21

    def predict(self, inputs, prediction_length, batch_size, context_length):
        out = []
        for x in inputs:
            ctx = x["context"][: x["n_targets"]]
            base = torch.nan_to_num(torch.nanmean(ctx, dim=1), nan=0.0)                 # (k,)
            fc = torch.nan_to_num(torch.nanmean(x["future_covariates"]), nan=0.0)
            q = (torch.tensor(LEVELS21)[None, :, None] * (1 + base[:, None, None] + fc)
                 * torch.arange(1, prediction_length + 1)[None, None, :])
            out.append(q)
        return out


@pytest.mark.parametrize("mode", C.MODES)
def test_a_alone_equals_within_a_fold_run(mode):
    h = _hxt()
    si0, ti0 = h.train_rows(np.array([0]), 30, T - 10)
    si, ti = h.train_rows(np.array([0, 1, 2]), 30, T - 10)
    alone = C.predict(InputPipe(), h, si0, ti0, 0, mode, chunk=7)
    together = C.predict(InputPipe(), h, si, ti, 0, mode, chunk=5)
    m = si == 0
    assert np.array_equal(alone, together[m], equal_nan=True) and np.isfinite(alone).any()


def test_b_nothing_fold_derived_enters():
    h = _hxt()
    si, ti = h.train_rows(np.array([0, 1, 2]), 30, T - 10)
    before = C.build_inputs(h, si, ti, 0, "cov")
    raw0 = h.hourly_targets_raw(si, ti)
    h.set_scale_floor((si[::2], ti[::2]))                       # a "fold's" floor from some fit rows
    after = C.build_inputs(h, si, ti, 0, "cov")
    for a, b in zip(before, after):                              # inputs: identical with or without any floor
        if a is None:
            assert b is None
            continue
        assert torch.equal(a["context"].nan_to_num(-999), b["context"].nan_to_num(-999))
        assert torch.equal(a["future_covariates"].nan_to_num(-999), b["future_covariates"].nan_to_num(-999))
    assert np.array_equal(raw0, h.hourly_targets_raw(si, ti), equal_nan=True)       # targets: floor-free
    t = h.hourly_targets(si, ti)                                 # = the standardised labels, back-transformed
    back = np.where(np.isfinite(t["yh"]), t["yh_cm"] + t["yh_cs"] * t["yh"], np.nan)
    assert np.allclose(back, raw0, equal_nan=True, atol=1e-4)
    assert not hasattr(h.ten, "st")                              # the fold-free build has no tensors or statistics


def _write_site_files(tmp, h, mode="uni", target=0):
    sites = np.asarray(h.ten.data.sites)
    files = {}
    for s in range(S):
        si, ti = h.train_rows(np.array([s]), 30, T - 10)
        q = C.predict(InputPipe(), h, si, ti, target, mode)
        p = tmp / f"{sites[s]}.npz"
        np.savez(p, si=si, ti=ti, site=sites[s], qm=q[:, :, None, :], ym=h.hourly_targets_raw(si, ti),
                 targets=np.asarray([target]), mode=mode, codepin_row="ROW", hourly_sha256=f"h{sites[s]}")
        files[str(sites[s])] = p
    return sites, files


def _checks(sites, tmp):
    """The A2 checks of the hardened assembly, satisfied here; tests/test_sonde_r3_chronos_assembly.py tests them."""
    return dict(mode="uni", target=0, rows_ok=lambda row: (True, ""), expected={str(s): (f"h{s}", "") for s in sites},
                hourly_dir=tmp)


def test_c_fold_files_are_the_per_site_files_filtered(tmp_path):
    m = _driver()
    h = _hxt()
    sites, files = _write_site_files(tmp_path, h)
    oof_si, oof_ti = h.train_rows(np.array([0, 2]), 30, T - 10)          # a fold whose out-of-fold sites are A, C
    a = m.assemble_oof(files, sites, oof_si, oof_ti, **_checks(sites, tmp_path))
    direct = C.predict(InputPipe(), h, oof_si, oof_ti, 0, "uni")          # a fold run over the same rows
    assert np.array_equal(a["si"], oof_si) and np.array_equal(a["ti"], oof_ti)
    assert np.array_equal(a["qm"][:, :, 0], direct, equal_nan=True)
    assert np.array_equal(a["ym"], h.hourly_targets_raw(oof_si, oof_ti), equal_nan=True)
    with pytest.raises(RuntimeError, match="cover"):                       # an out-of-fold row missing
        m.assemble_oof(files, sites, np.r_[oof_si, 0], np.r_[oof_ti, T - 9], **_checks(sites, tmp_path))
    with pytest.raises(RuntimeError, match="not out-of-fold"):             # a file row outside the fold
        m.assemble_oof(files, sites, oof_si[1:], oof_ti[1:], **_checks(sites, tmp_path))
