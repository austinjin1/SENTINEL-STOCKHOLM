# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 training helpers (``sentinel.hydromet_sota.r3.train``): the loss stays NaN-safe in the backward pass with
sparse labels (K1 attempt 1 found 0 x NaN gradients), and the sampler counts only labels the loss can use."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sentinel.hydromet_sota.r3 import a2s as M  # noqa: E402
from sentinel.hydromet_sota.r3 import pool as P  # noqa: E402
from sentinel.hydromet_sota.r3 import train as TRN  # noqa: E402


def _pool(S=6, T=900, seed=0):
    rs = np.random.default_rng(seed)
    dates = pd.date_range("2006-01-01", periods=T, freq="D")
    doy = dates.dayofyear.to_numpy()
    ta = ((10 + 12 * np.sin(2 * np.pi * (doy - 110) / 365.25))[None, :] + rs.normal(0, 2, (S, T))).astype("float32")
    tw = (0.8 * ta + 2).astype("float32")
    sparse = rs.uniform(size=(S, T)) < 0.3                      # 70 % of the cells unobserved
    y = {"temp_c_mean": np.where(sparse, tw, np.nan).astype("float32")}
    y["temp_c_max"] = np.where(sparse, tw + 1.5, np.nan).astype("float32")
    y["temp_c_7dadm"] = np.where(sparse, tw + 1.2, np.nan).astype("float32")
    y["do_mgl_mean"] = y["do_mgl_min"] = np.full((S, T), np.nan, "float32")
    inst_t = np.full((S, T), np.nan, "float32")
    inst_h = np.full((S, T), np.nan, "float32")
    inst_t[5, 800:820] = 15.0                                   # site 5: grab rows WITHOUT a time only
    static = pd.DataFrame({"elev_m": rs.uniform(0, 500, S), "UPLAND_SKM": rs.uniform(10, 1e4, S),
                           "ele_mt_cav": rs.uniform(0, 900, S)}, index=[f"s{i}" for i in range(S)])
    for v in y:
        y[v][5] = np.nan
    return P.R3Pool(list(static.index), np.array(["final_sonde"] * 5 + ["grab"]), np.array(["R1"] * S),
                    np.array(["0101"] * S), dates, doy, static, np.zeros((S, T, 11), "float32"), ta,
                    np.full((S, T), 8.0, "float32"), np.full((S, T), 0.7, "float32"), np.zeros((S, T, 4), "float32"),
                    y, inst_t, inst_h, np.zeros(S), {})


@pytest.mark.parametrize("arm", ["c1", "free_head"])
def test_loss_backward_is_finite_with_sparse_labels(arm):
    pool = _pool()
    idx = np.arange(5)
    sc, w = TRN.fit_scales(pool, idx), TRN.station_weights(pool)
    torch.manual_seed(0)
    model = M.build(arm, n_static=len(sc.z_mean), config="A").train()
    samp = TRN.WindowSampler(pool, idx, seed=0, batch=8)
    sites, end = samp.draw()
    b = TRN.batch_tensors(pool, sites, end, sc, "cpu")
    out = model(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], None)
    loss = TRN.loss_fn(out, b, sc, w, sites)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), n


def test_masked_square_is_zero_and_gradient_free_off_mask():
    p = torch.randn(2, 5, requires_grad=True)
    y = torch.tensor([[1.0, float("nan"), 2.0, float("nan"), 0.5], [float("nan")] * 5])
    m = torch.isfinite(y)
    e = TRN._masked_sq(p, y, m, 2.0)
    assert (e[~m] == 0).all()
    e.sum().backward()
    assert torch.isfinite(p.grad).all() and (p.grad[~m] == 0).all()


def test_sampler_and_weights_ignore_grab_rows_without_a_time():
    pool = _pool()
    w = TRN.station_weights(pool)
    assert w["inst_t"][5] == 0.0
    samp = TRN.WindowSampler(pool, np.array([5]), seed=0, batch=4)
    with pytest.raises(RuntimeError):
        samp.draw()                                             # site 5 holds only time-less grab rows
