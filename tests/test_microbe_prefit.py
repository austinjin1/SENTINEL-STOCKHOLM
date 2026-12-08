# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-fitted per-domain final models (sentinel/models/microbe/prefit.py). SYNTHETIC data only (tests/microbe_synth.py);
the real data, registry and runs folder are never touched."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe import archv2 as AV
from sentinel.models.microbe import prefit as PF
from sentinel.models.microbe.design import TARGET_NAMES, Design
from tests.microbe_synth import lodo_folds, make_design

NAMES = ("global_mean", "context_ridge", "context_rf", "ridge_clr", "rf_clr", "xgb_clr", "rf_clr_tuned",
         "xgb_clr_tuned", "ridge_v4clr", "xgb_v4clr", "xgb_clr_context", "xgb_v4clr_context", "xgb_v4mr")
TARGETS = ["log_sc", "log_tn", "ph"]


@pytest.fixture(scope="module")
def synth():
    d, _ = make_design(seed=3, n_domains=4, sites_per_domain=2, per_site=8, n_units=60)
    tr, te = lodo_folds(d.samples)[0]
    return d, tr, te


@pytest.mark.parametrize("name", NAMES)
def test_prefit_reproduces_fit_predict_exactly(synth, name):
    d, tr, te = synth
    ref = AV.fit_predict(name, d, tr, te, targets=TARGETS, seed=1, n_jobs=1)
    st = PF.fit_state(name, d, tr, targets=TARGETS, seed=1, n_jobs=1)
    got = PF.predict_state(st, d, te)
    np.testing.assert_array_equal(got[TARGETS].to_numpy(float), ref[TARGETS].to_numpy(float))


def test_reserve_route_without_descriptors_reproduces_too(synth):
    d, tr, te = synth
    ref = AV.fit_predict("xgb_v4clr", d, tr, te, targets=TARGETS, seed=0, n_jobs=1, params={"descriptors": False})
    st = PF.fit_state("xgb_v4clr", d, tr, targets=TARGETS, seed=0, n_jobs=1, params={"descriptors": False})
    np.testing.assert_array_equal(PF.predict_state(st, d, te)[TARGETS].to_numpy(float), ref[TARGETS].to_numpy(float))


def _with_extra_rows(d):
    """The same design plus SYNTHETIC rows of another simulation (new sequences and labels), as the claim-time
    design adds test rows to the development rows."""
    e, _ = make_design(seed=11, n_domains=2, sites_per_domain=1, per_site=5, n_units=40)
    S2 = e.samples.copy()
    S2.index = "H" + S2.index.astype(str)
    S2["sample_id"] = S2.index
    T2 = e.tokens.copy()
    T2["sample_id"] = "H" + T2["sample_id"].astype(str)
    S = pd.concat([d.samples, S2])
    T = pd.concat([d.tokens, T2], ignore_index=True)
    Q = pd.concat([d.sequences, e.sequences]).drop_duplicates("seq_id")
    return Design(S, T, Q, {"kind": "date_from", "date": "2030-01-01"}, False)


@pytest.mark.parametrize("name", ("ridge_clr", "xgb_v4clr", "xgb_v4mr", "xgb_clr_context"))
def test_selection_is_by_identity_so_extra_rows_change_nothing(synth, name):
    d, tr, te = synth
    st = PF.fit_state(name, d, tr, targets=TARGETS, seed=0, n_jobs=1)
    a = PF.predict_state(st, d, te)
    b = PF.predict_state(st, _with_extra_rows(d), te)
    np.testing.assert_array_equal(a.to_numpy(float), b.to_numpy(float))


def test_saved_state_is_written_once_and_loaded_only_at_its_pin(synth, tmp_path):
    d, tr, _ = synth
    st = PF.fit_state("ridge_clr", d, tr, targets=TARGETS, seed=0, n_jobs=1)
    p = tmp_path / "fold00" / "ridge_clr__seed0.pkl"
    sha = PF.save_state(st, p)
    assert PF.load_state(p, sha, name="ridge_clr", seed=0).name == "ridge_clr"
    with pytest.raises(PF.PrefitError):
        PF.save_state(st, p)                                    # written once
    with pytest.raises(PF.PrefitError):
        PF.load_state(p, "0" * 64)                              # pin mismatch
    with pytest.raises(PF.PrefitError):
        PF.load_state(p, sha, name="xgb_clr")                   # another model
    with pytest.raises(PF.PrefitError):
        PF.load_state(p, sha, seed=1)                           # another seed
    p.write_bytes(p.read_bytes() + b"\0")
    with pytest.raises(PF.PrefitError):
        PF.load_state(p, sha)                                   # changed after the pin
    with pytest.raises(PF.PrefitError):
        PF.load_state(tmp_path / "absent.pkl", sha)


def test_unsupported_models_are_refused(synth):
    d, tr, _ = synth
    with pytest.raises(PF.PrefitError):
        PF.fit_state("tabpfn_clr", d, tr, targets=TARGETS, seed=0, n_jobs=1)


def test_training_rows_only_are_read(synth):
    """A label of a non-training row never enters the fit: changing it leaves the state's predictions unchanged."""
    d, tr, te = synth
    st = PF.fit_state("xgb_v4clr", d, tr, targets=TARGETS, seed=0, n_jobs=1)
    S = d.samples.copy()
    S.loc[te, list(TARGET_NAMES)] = 1e6
    d2 = Design(S, d.tokens, d.sequences, {"kind": "date_from", "date": "2030-01-01"}, False)
    st2 = PF.fit_state("xgb_v4clr", d2, tr, targets=TARGETS, seed=0, n_jobs=1)
    np.testing.assert_array_equal(PF.predict_state(st, d, te).to_numpy(float), PF.predict_state(st2, d2, te).to_numpy(float))


# ------------------------------------------------------------------------------- the pinned path used inside the claim

def _pinned(tmp_path, d, models=(("ridge_clr", (0,)), ("xgb_clr", (0, 1)))):
    import hashlib
    import json

    from sentinel.models.microbe.splits import Fold

    folds = []
    units = {}
    for tr, te in lodo_folds(d.samples)[:2]:
        g = str(d.samples.loc[te[0], "domain_id"])
        folds.append(Fold(f"timeout|domain={g}", tr, te))
        for name, seeds in models:
            for s in seeds:
                st = PF.fit_state(name, d, tr, targets=TARGETS, seed=s, n_jobs=1)
                rel = f"P/timeout/domain={g}/{name}__seed{s}.pkl"
                units[f"P|timeout|{g}|{name}|{s}"] = {"path": rel, "sha256": PF.save_state(st, tmp_path / rel),
                                                      "family": "P", "route": "timeout", "domain": g, "model": name,
                                                      "seed": s}
    mans = {}
    for part in PF.PARTS:
        f = tmp_path / f"man_{part.replace(':', '_')}.json"
        f.write_text(json.dumps({"units": units if part == "P:timeout" else {}}))
        mans[part] = {"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    return {"prefit": {"dir": str(tmp_path), "manifests": mans}}, folds


def test_pinned_predictions_equal_the_states_and_nothing_is_fitted(synth, tmp_path, monkeypatch):
    d, _, _ = synth
    fr, folds = _pinned(tmp_path, d)
    assert PF.verify_pinned(fr) == 6
    monkeypatch.setattr(PF, "fit_state", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fitted in the claim")))
    got = PF.predict_pinned(fr, "P", "timeout", "ens_ridge_clr+xgb_clr", d, folds)
    want = []
    for f in folds:
        a = PF.predict_state(PF.load_state(tmp_path / f"P/timeout/domain={f.name.split('=')[1]}/ridge_clr__seed0.pkl",
                                           fr_sha(fr, f, "ridge_clr", 0)), d, f.test)
        b0 = PF.predict_state(PF.load_state(tmp_path / f"P/timeout/domain={f.name.split('=')[1]}/xgb_clr__seed0.pkl",
                                            fr_sha(fr, f, "xgb_clr", 0)), d, f.test)
        b1 = PF.predict_state(PF.load_state(tmp_path / f"P/timeout/domain={f.name.split('=')[1]}/xgb_clr__seed1.pkl",
                                            fr_sha(fr, f, "xgb_clr", 1)), d, f.test)
        want.append((a + (b0 + b1) / 2) / 2)
    np.testing.assert_array_equal(got.to_numpy(float), pd.concat(want).to_numpy(float))


def fr_sha(fr, f, name, seed):
    import json

    man = json.loads(open(fr["prefit"]["manifests"]["P:timeout"]["path"]).read())
    g = f.name.split("=")[1]
    return man["units"][f"P|timeout|{g}|{name}|{seed}"]["sha256"]


def test_a_changed_state_or_manifest_is_refused_before_the_claim(synth, tmp_path):
    d, _, _ = synth
    fr, folds = _pinned(tmp_path, d, models=(("ridge_clr", (0,)),))
    first = sorted(tmp_path.glob("P/timeout/*/ridge_clr__seed0.pkl"))[0]
    first.write_bytes(first.read_bytes() + b"\0")
    with pytest.raises(PF.PrefitError):
        PF.verify_pinned(fr)
    fr2, _ = _pinned(tmp_path / "b", d, models=(("ridge_clr", (0,)),))
    man = fr2["prefit"]["manifests"]["P:reserve"]
    open(man["path"], "a").write(" ")
    with pytest.raises(PF.PrefitError):
        PF.load_manifests(fr2)
    with pytest.raises(PF.PrefitError):
        PF.load_manifests({"prefit": {"dir": str(tmp_path), "manifests": {}}})


def test_a_missing_domain_state_is_refused(synth, tmp_path):
    d, _, _ = synth
    fr, folds = _pinned(tmp_path, d, models=(("ridge_clr", (0,)),))
    from sentinel.models.microbe.splits import Fold

    extra = Fold("timeout|domain=D99", folds[0].train, folds[0].test)
    with pytest.raises(PF.PrefitError, match="no pinned state"):
        PF.predict_pinned(fr, "P", "timeout", "ridge_clr", d, folds + [extra])
