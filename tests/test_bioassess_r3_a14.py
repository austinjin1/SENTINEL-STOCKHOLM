# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_14 (M5-F round 3): the TabPFN rev1 rules (N-2 on the G4 anchors, N-3 text), the final MEMLM / MEMLMc
ruling (M-1, M-2, M-4), and the optional ablation `ma_zs_flat`. Fixtures and registered rows only; nothing is fitted
on real data and no label is read."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REV1 = ROOT / "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md"
MEMLMC_RULING = ROOT / "docs/preregistration/bioassess_round3_lead_ruling_memlmc_20261208.md"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _consts(rel: str, names) -> dict:
    tree = ast.parse((ROOT / rel).read_text())
    return {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name) and t.id in names}


# ------------------------------------------------------------------------------------------ N-2: the G4 anchors
def test_a14_anchors_replace_only_the_tabpfn_rows_and_keep_the_stamped_table():
    G = _load("bioassess_f_g4_a14", "scripts/eval/bioassess_f_g4.py")
    assert G.ANCHOR_ROWS_STAMPED == {"ph": "4e68012cf38c", "cond": "938518145c42", "chloride": "9d8e98fa29b0",
                                     "no3n": "222a5f5f336c", "nh4n": "5794448dd2b4", "po4p": "d7a178c7a610"}
    assert set(G.ANCHOR_REPLACEMENT) == {"ph", "cond", "no3n", "po4p"}
    for k, rid in G.ANCHOR_ROWS.items():
        rep = G.ANCHOR_REPLACEMENT.get(k)
        assert rid == (rep["row"] if rep else G.ANCHOR_ROWS_STAMPED[k])
        if rep:
            assert "tabpfn" in rep["stamped_comparator"] and "tabpfn" not in rep["comparator"]


def test_a14_replacement_rows_follow_the_stamped_rule_on_the_registered_x_u_rows():
    """Each replacement is the X-U listed-comparator test row of the strongest non-TabPFN comparator by development
    `r2_anomaly` (seed 0) on the same X-U development rows; the stamped rows were against a TabPFN ensemble."""
    from sentinel.core.registry import read_registry

    G = _load("bioassess_f_g4_a14", "scripts/eval/bioassess_f_g4.py")
    rows = read_registry()
    by_id = {r.get("id"): r for r in rows}
    if not all(v["row"] in by_id for v in G.ANCHOR_REPLACEMENT.values()):
        pytest.skip("the M5-X rows are not in this registry copy")
    dev = [r for r in rows if r.get("experiment") == "bioassess_x_dev" and r.get("metric") == "r2_anomaly"
           and str(r.get("split", "")).startswith("X-U") and r.get("is_baseline")]
    for k, rep in G.ANCHOR_REPLACEMENT.items():
        new, old, d = by_id[rep["row"]], by_id[rep["stamped"]], by_id[rep["dev_row"]]
        assert new["metric"] == "delta_r2_anomaly_listed_comparator" and new["split"] == "X-U_test"
        assert new["model"] == f"ens_top2 - {rep['comparator']}" and new["target"] == old["target"] == d["target"]
        assert old["metric"] == "delta_r2_anomaly_confirmatory" and old["model"].endswith(rep["stamped_comparator"])
        cands = [r for r in dev if r["target"] == d["target"] and "pfn" not in str(r["model"]).lower()]
        best = max(cands, key=lambda r: float(r["value"]))
        assert best["id"] == d["id"] and d["config"]["model"] == rep["comparator"]
        assert new["ci_low"] is not None and new["ci_high"] is not None
    se_new, se_old = G.anchors(rows), G.anchors(rows, G.ANCHOR_ROWS_STAMPED)
    assert se_new["chloride"] == se_old["chloride"] and se_new["nh4n"] == se_old["nh4n"]
    assert all(se_new[k] != se_old[k] for k in G.ANCHOR_REPLACEMENT)


def test_a14_power_cells_carry_the_descriptive_reason_and_the_rule_is_unchanged():
    G = _load("bioassess_f_g4_a14", "scripts/eval/bioassess_f_g4.py")
    se = {"ph": 0.0135, "cond": 0.0087, "chloride": 0.0128, "no3n": 0.00586, "nh4n": 0.0053, "po4p": 0.0078}
    n_cl = {("F-T", "log10_no3n"): 3343, ("F-A", "ph"): 5592, ("F-T", "log10_nh4n"): 600}
    n_op = {k: 2 * v for k, v in n_cl.items()}
    rows = {(r["track"], r["target"], r["metric"]): r for r in G.power_table(n_cl, n_op, se)}
    no3 = rows[("F-T", "log10_no3n", "pooled_r2")]
    assert no3["mde_icc1"] == pytest.approx(4.233 * 0.00586 * math.sqrt(2149 / 3343))
    assert no3["mde_icc1"] <= 0.02 and no3["confirmatory"] and no3["descriptive_reason"] is None
    ph = rows[("F-A", "ph", "r2_anomaly")]
    assert not ph["confirmatory"] and "above the stamped 0.02" in ph["descriptive_reason"]
    assert f"{ph['mde_icc1']:.4f}" in ph["descriptive_reason"]
    small = rows[("F-T", "log10_nh4n", "pooled_r2")]
    assert not small["confirmatory"] and "fewer than the stamped 650" in small["descriptive_reason"]
    src = (ROOT / "scripts/eval/bioassess_f_g4.py").read_text()
    body = src[src.index("def cmd_power("):src.index("def cmd_codes(")]
    for key in ('"anchor_rows_stamped"', '"anchor_replacement"', '"se_anchors_stamped"',
                '"confirmatory_cells_with_stamped_anchors"', '"anchor_rule"'):
        assert key in body


# ------------------------------------------------------------------------------------------ N-3, M-1, M-2
def test_a14_claim_texts_are_the_rulings_sentences_verbatim():
    R = _load("bioassess_f_fdev_a14", "scripts/eval/bioassess_f_fdev.py")
    n3, m1 = R.CLAIM_TEXTS[:2]
    assert R.CLAIM_TEXTS[2:] == ("Non-published baselines were not compared, by project decision.",)   # addendum_20
    assert f'"{n3}"' in REV1.read_text().replace("\n", " ")
    assert f'"{m1}"' in MEMLMC_RULING.read_text().replace("\n", " ")
    assert "tabpfn" not in " ".join(R.REQUIRED_REFS["F-A"] + R.REQUIRED_REFS["F-Z"]).lower()


def test_a14_memlmc_is_not_compared_and_memlm_is_the_only_memlm_reference():
    R = _load("bioassess_f_fdev_a14", "scripts/eval/bioassess_f_fdev.py")
    # addendum_18: MEMLM's diatom variants join it (lead ruling B7, row 3e6181336374); MEMLMc stays not compared
    assert R.MEMLM_REFS == ("memlm_authors", "memlm_authors_dia", "memlm_authors_2a")
    assert "memlmc_authors" in R.NOT_COMPARED and "16cb265461d0" in R.NOT_COMPARED["memlmc_authors"]
    assert "memlmc_authors" not in R.REQUIRED_REFS["F-A"] + R.REQUIRED_REFS["F-Z"]
    M = _load("bioassess_f_memlm_fdev_a14", "scripts/eval/bioassess_f_memlm_fdev.py")
    with pytest.raises(SystemExit, match="not compared, reason: cost"):
        M.refuse_not_compared("memlmc")
    M.refuse_not_compared("memlm")
    src = (ROOT / "scripts/eval/bioassess_f_memlm_fdev.py").read_text()
    for fn in ("def cmd_run(", "def cmd_choose_form("):
        body = src[src.index(fn):]
        assert body.index("refuse_not_compared(a.method)") < body.index("_runner_module()")   # before any IO


# ------------------------------------------------------------------------------------------ M-4: x2 up to 3 h
def test_a14_ukdev_loop_kill_bound(tmp_path):
    loop = ROOT / "scripts/eval/bioassess_r3_ukdev_loop.sh"
    txt = loop.read_text()
    assert 'KILL_MIN="${KILL_MIN:-115}"' in txt and "$(( KILL_MIN * 60 ))" in txt and "115 * 60" not in txt
    env = {**os.environ, "KILL_MIN": "200", "SENTINEL_RUNS": str(tmp_path)}
    r = subprocess.run(["bash", str(loop), "w", "0" * 64, "pool_mean", "1"], env=env, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 2 and "3-hour" in r.stderr and not (tmp_path / "bioassess").exists()
    q = (ROOT / "scripts/eval/bioassess_r3_cpu_queue_14.sh").read_text()
    assert q.count("KILL_MIN=175") == 1 and 'KILL_MIN=175 bash "$LOOP" x2' in q


# ------------------------------------------------------------------------------------------ ma_zs_flat
def test_a14_ma_zs_flat_is_ma_zs_without_lineage_and_outside_the_cap():
    import torch  # noqa: F401

    from sentinel.models.bioassess import bioset_ma as MA
    from sentinel.models.bioassess import ftrack as F

    assert "ma_zs_flat" not in MA.RECIPES and "ma_zs_flat" not in F.CONFIGS and len(F.CONFIGS) <= F.CONFIG_CAP
    flat, zs = MA.recipe("ma_zs_flat"), MA.recipe("ma_zs")
    assert flat["lineage"] is False and "lineage" not in zs
    assert {k: v for k, v in flat.items() if k not in ("lineage", "name")} == \
        {k: v for k, v in zs.items() if k != "name"}
    vocab = {lv: (500 if lv == "name" else 60) for lv in MA.LEVELS}
    m_flat = MA.build_ma(flat, vocab, 8, 3, {"invertebrate": 4, "diatom": 3}, 5)
    m_zs = MA.build_ma(zs, vocab, 8, 3, {"invertebrate": 4, "diatom": 3}, 5)
    names_flat = [n for n, _ in m_flat.named_parameters()]
    assert not [n for n in names_flat if ".lineage." in n] and [n for n, _ in m_zs.named_parameters() if ".lineage." in n]
    n_lin = sum(p.numel() for n, p in m_zs.named_parameters() if ".lineage." in n)
    assert sum(p.numel() for p in m_zs.parameters()) - sum(p.numel() for p in m_flat.parameters()) == n_lin
    c = _consts("scripts/eval/bioassess_f_ukdev.py", ("UK_MA_RECIPES", "UK_MA_ABLATIONS", "NOT_TABLED_R3",
                                                       "UK_CANDIDATE_MODELS"))
    assert c["UK_MA_RECIPES"] == ("ma_zs", "ma_zs_inv") and c["UK_MA_ABLATIONS"] == ("ma_zs_flat",)
    for nm in ("ma_zs_flat", "ma_zs_flat_noregion"):         # B2: never tabled or scored before the gates
        assert nm.startswith(c["NOT_TABLED_R3"]) and nm not in c["UK_CANDIDATE_MODELS"]


def test_a14_ma_zs_flat_token_embedding_ignores_lineage_ids():
    import torch

    from sentinel.models.bioassess import bioset_ma as MA

    vocab = {lv: (50 if lv == "name" else 20) for lv in MA.LEVELS}
    m = MA.build_ma(MA.recipe("ma_zs_flat"), vocab, 8, 3, {"invertebrate": 4, "diatom": 3}, 5)
    emb = next(mod for mod in m.modules() if type(mod).__name__ == "TokenEmbedding")
    lev = torch.randint(1, 20, (2, 5, len(MA.LEVELS)))
    lev2 = lev.clone()
    lev2[..., :-1] = torch.randint(1, 20, lev2[..., :-1].shape)          # other lineage ids, same names
    feat = torch.randn(2, 5, MA.N_TOKEN_FEAT)
    emb.eval()
    assert torch.allclose(emb(lev, feat, 0), emb(lev2, feat, 0))


# ------------------------------------------------------------------------------------------ launchers
def test_a14_launchers_parse_and_the_ablation_loop_yields_to_pcq():
    for f in ("bioassess_r3_cpu_queue_14.sh", "bioassess_r3_postg4_14.sh", "bioassess_r3_ma_ablation_loop.sh",
              "bioassess_r3_ukdev_loop.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts/eval" / f)]).returncode == 0, f
    a = (ROOT / "scripts/eval/bioassess_r3_ma_ablation_loop.sh").read_text()
    assert 'SENTINEL_GPUS="${SENTINEL_GPUS:-6,7,8,9}"' in a and "hydromet_r3_loro_pcq" in a
    assert a.index("pcq_waiting") < a.index('pass $i start') and "--max-minutes \"$MAX_MIN\"" in a
    snippet = a[a.index("<< 'EOF'") + len("<< 'EOF'"):a.index("\nEOF\n")]
    compile(snippet, "pcq_waiting", "exec")
    p = (ROOT / "scripts/eval/bioassess_r3_postg4_14.sh").read_text()
    assert "--method memlm " in p and "memlmc" not in p.replace("MEMLMc is not compared", "")
    assert 'mrun F-A proportion "$conf" && mrun F-A hellinger "$conf"' in p and "choose-form --method memlm" in p
    q = (ROOT / "scripts/eval/bioassess_r3_cpu_queue_14.sh").read_text()
    assert "--recipe ma_zs_flat --time-only 2" in q and "5400 //" in q
