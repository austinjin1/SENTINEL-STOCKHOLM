# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SatWQ-Atlas, its data table, parity comparators, SRF mapping and code pin: synthetic data only."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import satwq as V1  # noqa: E402
from sentinel.models.orbit_v3 import atlas as A  # noqa: E402
from sentinel.models.orbit_v3 import atlas_data as AD  # noqa: E402
from sentinel.models.orbit_v3 import comparators as PC  # noqa: E402
from sentinel.models.orbit_v3 import srf as SRF  # noqa: E402

L57 = {"L5": {"B1": 485.6, "B2": 570.0, "B3": 660.0, "B4": 838.9, "B5": 1677.0, "B7": 2217.0},
       "L7": {"B1": 478.6, "B2": 560.6, "B3": 661.0, "B4": 835.0, "B5": 1650.0, "B7": 2208.0},
       "L8": {"B1": 443.0, "B2": 482.6, "B3": 561.3, "B4": 654.6, "B5": 864.6, "B6": 1609.1, "B7": 2201.2},
       "L9": {"B1": 442.8, "B2": 482.3, "B3": 560.9, "B4": 654.3, "B5": 864.6, "B6": 1608.4, "B7": 2201.1}}


@pytest.fixture(scope="module")
def table():
    return SRF.centroids(landsat=L57)


# ------------------------------------------------------------------------------------------------------ SRF

def test_srf_mapping(table):
    assert SRF.band_of("L8", 865, table)[0] == "B5"
    assert SRF.s2_band_name("S2A", 492, table) == "B02"
    assert SRF.s2_band_name("S2B", 864, table) == "B8A"
    for s, nms in SRF.AQUACORR_BANDS.items():
        for nm in nms:
            SRF.band_of(s, nm, table)               # every AquaCorr band maps within 15 nm
    with pytest.raises(SRF.SRFError):
        SRF.band_of("L5", 486, SRF.centroids(pin=Path("/nonexistent.json")))
    real = SRF.centroids()                                    # the official USGS pin (O12), files re-hashed
    assert abs(real["L5"]["B1"] - 486.26) < 0.05 and abs(real["L8"]["B5"] - 864.5710894862697) < 1e-6   # = srf_info
    lam = SRF.view_a_lambda(["L8", "S2A"], np.array([[443.0, np.nan], [665.0, 2202.0]]), table)
    assert np.isnan(lam[0, 1]) and abs(lam[1, 0] - 664.6) < 1 and abs(lam[0, 0] - 443.0) < 1


# ---------------------------------------------------------------------------------------------- synthetic data

def _synthetic(table, n_dev=40, n_aq=60, seed=0):
    rng = np.random.default_rng(seed)
    P = 6
    roles = np.where(np.arange(n_dev) % 4 == 0, "val", "train")
    dates = pd.Timestamp("2019-05-01") + pd.to_timedelta(rng.integers(0, 600, n_dev), "D")
    dev = pd.DataFrame({"row_id": [f"d{i}" for i in range(n_dev)], "platform": rng.choice(["S2A", "S2B"], n_dev),
                        "sun_zenith": rng.uniform(20, 60, n_dev), "view_zenith": rng.uniform(0, 10, n_dev),
                        "sun_azimuth": rng.uniform(100, 200, n_dev), "view_azimuth": rng.uniform(0, 300, n_dev),
                        "date": dates, "role": roles, "block": [f"B{i % 7}" for i in range(n_dev)],
                        "waterbody": [f"L{i % 5}" for i in range(n_dev)], "in_lake": True, "buffer_excluded": False})
    dev["tblock"] = np.where(dev.date.dt.year <= 2021, "train", "val")
    dev["cell"] = dev.role + "x" + dev.tblock
    for t in AD.TARGETS:
        dev[t] = 10 ** rng.normal(0.5, 0.4, n_dev)
    pix = {"refl": rng.uniform(0.0, 0.08, (n_dev, P, 12)).astype(np.float32),
           "n_pix": rng.integers(1, P + 1, n_dev).astype(np.int32),
           "offsets": rng.integers(-3, 4, (n_dev, P, 2)).astype(np.float32)}
    sens = rng.choice(["S2A", "L8", "L5", "L7", "S2B", "L9"], n_aq)
    mids = np.arange(1000, 1000 + n_aq)
    acq = pd.DataFrame({"matchup_id": mids, "sensor": sens,
                        "date": pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 2000, n_aq), "D"),
                        "sza": rng.uniform(20, 60, n_aq), "vza": rng.uniform(0, 10, n_aq),
                        "raa": rng.uniform(0, 180, n_aq), "window_valid_pixels": rng.integers(5, 400, n_aq)})
    for k in range(AD.N_SLOTS):
        nm = np.array([SRF.AQUACORR_BANDS[s][k] if k < len(SRF.AQUACORR_BANDS[s]) else np.nan for s in sens], float)
        acq[f"nm_{k}"] = nm
        acq[f"med_{k}"] = np.where(np.isfinite(nm), rng.uniform(0.0005, 0.02, n_aq), np.nan)
        acq[f"std_{k}"] = np.where(np.isfinite(nm), rng.uniform(0, 0.002, n_aq), np.nan)
        acq[f"cv_{k}"] = np.where(np.isfinite(nm), rng.uniform(0, 0.3, n_aq), np.nan)
    rows = acq.iloc[: n_aq // 2][["matchup_id", "sensor", "date"]].copy()
    rows["role"] = np.where(np.arange(len(rows)) % 3 == 0, "val", "train")
    rows["block"] = [f"B{i % 7}" for i in range(len(rows))]
    rows["waterbody"] = [f"L{i % 5}" for i in range(len(rows))]
    rows["in_lake"], rows["buffer_excluded"] = True, False
    rows["tblock"] = np.where(rows.date.dt.year <= 2021, "train", "val")
    rows["cell"] = rows.role + "x" + rows.tblock
    rows["protected"] = False
    for t in AD.TARGETS:
        rows[t] = 10 ** rng.normal(0.5, 0.4, len(rows))
    tg = pd.concat([pd.DataFrame({"kind": "dev", "key": dev.row_id}),
                    pd.DataFrame({"kind": "aq", "key": rows.matchup_id.astype(str)})], ignore_index=True)
    tg["t"] = np.arange(len(tg))
    hist = pd.DataFrame({"t": np.repeat(tg.t.to_numpy()[:20], 3), "member": rng.choice(mids, 60),
                         "slot": np.tile([0, 1, 2], 20), "dt_days": rng.integers(-300, 300, 60)})
    va = pd.DataFrame({"row_id": dev.row_id[:10], "matchup_id": [m for m, s in zip(mids, sens)
                                                                 if s.startswith("S2")][:10]})
    v6 = {"rows": rows, "acq": acq, "targets": tg, "history": hist, "view_a": va, "info": {}}
    return dev, pix, v6


@pytest.fixture(scope="module")
def tab(table):
    dev, pix, v6 = _synthetic(table)
    return AD.assemble(dev, pix, v6, table)


def test_assemble(tab):
    nd = tab.meta["n_dev"]
    assert (tab.s_idx[:nd] >= 0).all() and (tab.s_idx[nd:] < 0).all()
    assert (tab.a_idx[:10] >= 0).all() and (tab.a_idx[10:nd] < 0).all() and (tab.a_idx[nd:] >= 0).all()
    assert (tab.h_idx >= 0).sum() > 0 and tab.h_idx.shape[1] == AD.H_SLOTS
    rho = tab.store.refl[np.isfinite(tab.store.refl)]
    assert rho.max() <= 0.02                                 # the stored values, no π factor
    cl = AD.cells(tab)
    assert not (cl["inner"] & (tab.df.kind == "aq").to_numpy()).any()


# ---------------------------------------------------------------------------------------------------- model

def _batch(tab, n=16, train=True, **kw):
    rows = np.arange(len(tab.df))[:n] if not train else np.random.default_rng(1).choice(len(tab.df), n, False)
    ds = AD.AtlasSet(tab, rows, np.zeros((len(rows), 4), np.float32), **kw)
    aug = {"p_view_drop": 0.3, "p_set_drop": 0.3, "p_pixel_subset": 0.3, "mult_noise": 0.02}
    return ds, ds.batch(np.arange(len(rows)), "cpu", train=train, rng=np.random.default_rng(2), aug=aug)


def test_forward_backward(tab):
    torch.manual_seed(0)
    m = A.SatWQAtlas(4)
    ds, (xb, y, ym) = _batch(tab, n=len(tab.df))
    logw, mu, sg = m(**xb)
    assert logw.shape == (len(tab.df), 4, 5) and torch.isfinite(mu).all() and (sg > 0).all()
    from sentinel.models.orbit_v2.train import mixture_loss

    loss = mixture_loss(logw, mu, sg, y, ym.float())
    loss.backward()
    assert m.val_embed[0].weight.grad is not None


def test_every_row_keeps_a_view(tab):
    for seed in range(5):
        ds = AD.AtlasSet(tab, np.arange(len(tab.df)), np.zeros((len(tab.df), 4), np.float32))
        xb, _, _ = ds.batch(np.arange(len(tab.df)), "cpu", train=True, rng=np.random.default_rng(seed),
                            aug={"p_view_drop": 0.9})
        have = np.zeros(len(tab.df), int)
        for k in ("s_rows", "a_rows"):
            if k in xb:
                have[xb[k].numpy()] += 1
        assert (have >= 1).all()


def test_view_s_equals_v1_at_init(tab):
    """With E_proc and the side MLPs at zero, view S reproduces v1's chip embedding from the transferred weights."""
    torch.manual_seed(0)
    v1 = V1.SatWQNet(n_geo=7, n_ctx=5)
    m = A.SatWQAtlas(4)
    done = m.load_v1_encoder(v1.state_dict())
    assert {n.split(".")[0] for n in done} == set(A.TRANSFER)
    m.eval()
    v1.eval()
    ds = AD.AtlasSet(tab, np.arange(8), np.zeros((8, 4), np.float32))
    xb, _, _ = ds.batch(np.arange(8), "cpu", train=False, aug={})
    with torch.no_grad():
        es = m.embed_view_s(xb["s_refl"], xb["s_lam"], xb["s_band_mask"], xb["s_pix_mask"], xb["s_offsets"])
        C, P, B = xb["s_refl"].shape
        flat = xb["s_pix_mask"].reshape(-1)
        emb = torch.zeros(C * P, 64)
        lam_p = xb["s_lam"][:, None, :].expand(C, P, B).reshape(-1, B)
        emb[flat] = v1.encode_pixels(xb["s_refl"].reshape(-1, B)[flat], lam_p[flat],
                                     xb["s_band_mask"].reshape(-1, B)[flat])
        off = xb["s_offsets"]
        r = torch.sqrt((off ** 2).sum(-1, keepdim=True))
        emb = emb.reshape(C, P, 64) + v1.pix_pos(torch.cat([off, r], -1) / 7.0)
        att, _ = v1.pool(v1.pool_q.expand(C, -1, -1), emb, emb, key_padding_mask=~xb["s_pix_mask"])
        mk = xb["s_pix_mask"].float()[..., None]
        ref = v1.pool_proj(torch.cat([att[:, 0], (emb * mk).sum(1) / mk.sum(1).clamp(min=1)], -1))
    assert torch.allclose(es, ref, atol=1e-5)


def test_onehot_history_off_and_switches(table):
    dev, pix, v6 = _synthetic(table)
    voc = SRF.band_vocab(table)
    tab = AD.assemble(dev, pix, v6, table, voc=voc)
    m = A.SatWQAtlas(4, band_mode="onehot", n_band_ids=len(voc), use_history=False)
    ds = AD.AtlasSet(tab, np.arange(len(tab.df)), np.zeros((len(tab.df), 4), np.float32), onehot=True,
                     history_off=True, view_a_off=True)
    xb, _, _ = ds.batch(np.arange(len(tab.df)), "cpu", train=False, aug={})
    assert "m_owner" not in xb and "a_rows" not in xb and "s_bid" in xb
    logw, mu, sg = m(**xb)
    assert torch.isfinite(mu).all()
    ds2 = AD.AtlasSet(tab, np.arange(len(tab.df)), np.zeros((len(tab.df), 4), np.float32), members_s2_only=True)
    xb2, _, _ = ds2.batch(np.arange(len(tab.df)), "cpu", train=False, aug={})
    if "m_owner" in xb2:
        mem_sensors = tab.store.sensor[tab.h_idx[xb2["m_owner"].numpy(), xb2["m_slot"].numpy()]]
        assert set(mem_sensors) <= {"S2A", "S2B"}


# ---------------------------------------------------------------------------------------------- comparators

def test_parity_frames(tab):
    va = PC.view_a_frame(tab)
    assert va.shape[0] == len(tab.df) and va["a_red"].notna().sum() > 0
    l5 = (tab.df.sensor == "L5").to_numpy() & (tab.a_idx >= 0)
    assert va.loc[l5, "a_coastal"].isna().all()                 # TM has no coastal band
    h = PC.history_frame(tab)
    assert h.shape == (len(tab.df), 28) and h.notna().any().any()
    X, rows = PC.mdn_matrix("acolite_L57", tab)
    assert rows.sum() == ((tab.df.sensor.isin(["L5", "L7"])).to_numpy() & (tab.a_idx >= 0)).sum()
    Xp, rp = PC.mdn_matrix("acolite_pooled+hist", tab, h)
    assert Xp.shape[1] == 6 + 28
    F, fill = PC.fill_inputs(Xp, rp)
    assert np.isfinite(F[rp]).all()


# ----------------------------------------------------------------------------------------------- code pin

def test_code_pin(tmp_path):
    from sentinel.models.orbit_v3 import codepin as CP

    files = CP.files_for(CP.ATLAS_ENTRY)
    assert "sentinel/models/orbit_v3/atlas.py" in files and "sentinel/models/orbit_v2/arm.py" in files
    reg = tmp_path / "registry.jsonl"
    m = CP.pin_map(CP.ATLAS_ENTRY)
    reg.write_text(json.dumps({"id": "x1", "experiment": CP.EXPERIMENT, "extra": {"pre_review": True,
                                                                                  "sha256": m}}) + "\n")
    assert CP.require_code_pin(CP.ATLAS_ENTRY, what="t", registry_path=reg)["id"] == "x1"
    bad = dict(m)
    bad["sentinel/models/orbit_v3/atlas.py"] = "0" * 64
    reg.write_text(json.dumps({"id": "x2", "experiment": CP.EXPERIMENT, "extra": {"pre_review": True,
                                                                                  "sha256": bad}}) + "\n")
    with pytest.raises(CP.CodePinError):
        CP.require_code_pin(CP.ATLAS_ENTRY, what="t", registry_path=reg)


def test_atlas_config_refuses_unfilled_base_and_drift(tmp_path):
    from sentinel.core import paths
    from sentinel.models.orbit_v2.arm import ArmError
    from sentinel.models.orbit_v3 import atlas_train as AT

    cfg_file = paths.REPO_ROOT / "configs" / "orbit_v3" / "atlas.yaml"
    real = AT.resolve(cfg_file, variant="main")                 # §2.1 recipe bound to the candidate on disk
    assert real["v1"]["ssl"]["enabled"] and real["v1"]["finetune"]["aug"]["p_rgbn"] == 0
    assert real["base"]["selection_registry_row"] == "cd8afa764afb"
    wrong = tmp_path / "wrong.yaml"
    txt = cfg_file.read_text()
    bound = re.search(r"candidate_sha256: ([0-9a-f]{64})", txt).group(1)   # whichever candidate the config names
    wrong.write_text(txt.replace(bound, ("1" if bound[0] == "0" else "0") + bound[1:]))
    with pytest.raises(ArmError):                               # R-02: bound to the candidate on disk
        AT.resolve(wrong, variant="main")
    smoke = AT.resolve(cfg_file, variant="a_b", smoke=True, smoke_base=Path("configs/orbit/satwq.yaml"))
    assert smoke["band_mode"] == "onehot" and not smoke["selectable"]
    drift = tmp_path / "atlas.yaml"
    drift.write_text(cfg_file.read_text().replace("p_view_drop: 0.3", "p_view_drop: 0.2"))
    with pytest.raises(AT.AtlasConfigError):
        AT.resolve(drift, variant="main", smoke=True, smoke_base=Path("configs/orbit/satwq.yaml"))


def test_vectorised_nanpercentile_equals_numpy():
    rng = np.random.default_rng(3)
    a = rng.random((200, 32, 7)).astype(np.float32)
    a[rng.random(a.shape) < 0.5] = np.nan
    a[:5] = np.nan                                              # all-NaN rows
    a[5:10, 1:] = np.nan                                        # one finite member
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanpercentile(a.astype(np.float64), [10, 25, 50, 75, 90], axis=1)
    got = PC.nanpercentile_axis1(a, (10, 25, 50, 75, 90))
    assert np.allclose(np.nan_to_num(got, nan=-9), np.nan_to_num(ref, nan=-9), atol=1e-6)


def test_fill_values_are_missing_bands(table):
    dev, pix, v6 = _synthetic(table)
    acq = v6["acq"].copy()
    acq.loc[0, "med_0"] = 9.97e36                               # the S2A SWIR2 fill value of dev_v6a
    acq.loc[1, "med_1"] = -3.0
    st = AD.make_store(acq, table)
    assert np.isnan(st.refl[0, 0]) and np.isnan(st.refl[1, 1]) and np.all(st.side[0, 0] == 0)
    assert np.isfinite(st.refl[2][np.isfinite(acq.loc[2, [f"nm_{k}" for k in range(AD.N_SLOTS)]].to_numpy(float))]).all()
    m = A.SatWQAtlas(4)
    ds = AD.AtlasSet(AD.assemble(dev, pix, {**v6, "acq": acq}, table), np.arange(20), np.zeros((20, 4), np.float32))
    xb, _, _ = ds.batch(np.arange(20), "cpu", train=False, aug={})
    logw, mu, sg = m(**xb)
    assert torch.isfinite(mu).all() and torch.isfinite(sg).all()
