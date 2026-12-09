# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_16 (M5-F round 3): the labelled design with the UK-only targets missing on French rows, the post-G4
launcher that replaces `bioassess_r3_postg4_14.sh`, and the two MEMLM lanes as a work-item queue. Synthetic data and
static checks only; no label of the real design is read."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
sys.path.insert(0, str(ROOT / "tests"))


def test_a16_build_dev_leaves_the_uk_only_targets_missing_on_french_rows(monkeypatch, tmp_path):
    import test_bioassess_f as T
    from test_bioassess_f_fdev_runner import _split

    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdesign as FS
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    D = T._toy()
    S = D.samples.copy()
    for c in FV.DELIVERED_COLS:
        S[c] = np.nan
    fr = S.index[(S["source"] == "fr").to_numpy()]
    Yin = D.Y.copy()
    Yin.loc[fr, :] = np.nan
    Din = FD.MADesign(S, D.tokens, Yin, {"codes_sha256": F.codes_sha256()})   # provenance (addendum_17)
    uk_only = [c for c in FD.Y_COLUMNS if c.split("__")[0] in ("log10_ton_mg_l", "log10_alk_mg_l")]
    assert len(uk_only) == 4
    french = [c for c in FD.Y_COLUMNS if c not in uk_only]
    lab = pd.DataFrame(np.arange(len(fr) * len(french), dtype=float).reshape(len(fr), len(french)), index=fr,
                       columns=french)                       # what `french_labels` returns: no UK-only column
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(FS, "french_labels", lambda S_fr, d=None: (lab.reindex(S_fr.index), {"n_analyses_kept": 1}))
    Dl, rep = FS.build_dev(Din, split_file=_split(tmp_path / "s.json"))
    assert rep["no_french_label_rule"] == uk_only
    assert Dl.Y.loc[fr, uk_only].isna().all().all()
    np.testing.assert_array_equal(Dl.Y.loc[fr, french].to_numpy(float), lab.to_numpy(float))
    uk = S.index[(S["source"] != "fr").to_numpy()]
    pd.testing.assert_frame_equal(Dl.Y.loc[uk], D.Y.loc[uk])            # UK labels untouched


def test_a16_launchers_parse():
    for f in ("bioassess_r3_postg4_16.sh", "bioassess_r3_memlm_lanes_16.sh"):
        assert subprocess.run(["bash", "-n", str(EV / f)]).returncode == 0, f


def test_a16_postg4_skips_the_finished_chemistry_runs_no_memlm_and_resumes_x2_last():
    s = (EV / "bioassess_r3_postg4_16.sh").read_text()
    assert "EXTRACT_full.json" in s and "get('chemistry') == 'full'" in s
    assert "$MEM\" run" not in s and "memlm_lane()" not in s and "memlm_lane &" not in s
    assert s.rindex("region-offset") < s.index('KILL_MIN=175 bash "$REPO/scripts/eval/bioassess_r3_ukdev_loop.sh" x2')
    assert s.index('step "labelled design"') < s.index('step "chunk plan"') < s.index("postg4_16 chunk epochs")


def test_a16_memlm_items_are_claimed_once_and_m2_waits_for_w1():
    s = (EV / "bioassess_r3_memlm_lanes_16.sh").read_text()
    assert 'claim() { mkdir "$MARK/claim_$1" 2> /dev/null; }' in s
    assert 'FA_ITEMS+=("proportion:$t" "hellinger:$t")' in s and "--method memlm " in s
    assert "memlmc" not in s.replace("MEMLMc is not compared", "")
    assert s.count("choose-form --method memlm --track F-A") == 1 and "claim choose" in s
    assert s.index('postg4_16 chunk epochs') < s.index("lane M1 &") < s.index('w1 done') < s.index("lane M2 )")
    assert "(l < 60 && n < 3) || (l >= 60 && n < 2)" in s and "/.cpu_slot.lock" in s


def test_a16_claims_are_exclusive(tmp_path):
    """Two lanes racing for the same items: each item is taken exactly once."""
    s = (EV / "bioassess_r3_memlm_lanes_16.sh").read_text()
    claim = s[s.index("claim() {"):s.index("\n", s.index("claim() {"))]
    script = f'MARK={tmp_path}\n{claim}\nfor it in a b c d e f; do claim "$it" && echo "$1:$it"; done'
    p1 = subprocess.Popen(["bash", "-c", script, "x", "L1"], stdout=subprocess.PIPE, text=True)
    p2 = subprocess.Popen(["bash", "-c", script, "x", "L2"], stdout=subprocess.PIPE, text=True)
    got = p1.communicate()[0].split() + p2.communicate()[0].split()
    assert sorted(g.split(":")[1] for g in got) == list("abcdef")
