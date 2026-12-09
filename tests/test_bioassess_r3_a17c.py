# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_17c: the MEMLM diatom-variant cost probe builds the ruled rows and features (lead rulings §2.3 (i), (ii))
and keeps no prediction. Toy design only."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _split  # noqa: E402,F401


def _probe():
    spec = importlib.util.spec_from_file_location("memlm_dia_probe_t",
                                                  ROOT / "scripts/eval/bioassess_r3_memlm_dia_probe.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["memlm_dia_probe_t"] = m
    spec.loader.exec_module(m)
    return m


def test_a17c_probe_rows_and_features_follow_the_ruling(R, tmp_path):
    from sentinel.models.bioassess import fdev as FV

    P = _probe()
    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json"))
    M = types.SimpleNamespace(OUT=tmp_path / "fdev" / "memlm", content_digest=lambda f: "x")
    S = Dl.samples
    TB = FV.TaxonBlocks(Dl)
    t = "ph__pm30d"
    tr, _ = R.pool_and_test(S, "F-A", "G1")
    for variant, keep in (("dia", S.loc[tr, "diatom_key"].notna().to_numpy()),
                          ("2a", S.loc[tr, "diatom_key"].notna().to_numpy() & S.loc[tr, "has_inv"].to_numpy(bool))):
        a = types.SimpleNamespace(track="F-A", unit="G1", target=t, form="proportion", variant=variant)
        d, meta = P.prepare(M, R, Dl, TB, a)
        rows = tr[keep]
        assert meta["n_train_labelled"] == int(np.isfinite(Dl.Y.loc[rows, t].to_numpy(float)).sum()), variant
        want = sum(meta["n_taxa"].values()) + 2 * len(meta["n_taxa"])            # taxa + 2 descriptors per modality
        assert meta["n_features"] == want and (d / "in.npz").exists()
    assert not (tmp_path / "fdev" / "pred").exists()                              # nothing stored as a prediction
