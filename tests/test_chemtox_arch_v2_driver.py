"""Tests for the driver's job enumeration and context (synthetic pool only; no registry write,
no protected read)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import arch_v2_driver as D
from sentinel.models.chemtox import arch_v2_grid as GRID
from sentinel.models.chemtox import arch_v2_harness as H


def test_job_list_covers_every_cpu_configuration_on_every_fold_in_the_declared_order():
    cfg = ARMS.load_config()
    jobs = D.job_list()
    for track, n_folds in (("T1", 4), ("T6", 4)):          # T6 = S1-S3 + the T6b cell
        es = ARMS.entries(cfg, track)
        expected_cfgs = sum((int(es[e]["configs"]) if e in GRID._FAMILY else 1)
                            for e in H.CPU_ENTRIES[track])
        mine = [j for j in jobs if j["track"] == track]
        assert len(mine) == expected_cfgs * n_folds, track
        assert set(j["entry"] for j in mine) == set(H.CPU_ENTRIES[track]) == set(D.ORDER[track])
        # the mandatory references run before any candidate (§4.2 "built first")
        first = {e: next(i for i, j in enumerate(mine) if j["entry"] == e) for e in D.ORDER[track]}
        cands = [e for e in D.ORDER[track] if es[e]["role"] == "candidate"]
        for r in ("r1_monotone_gbm", "r2_aft_gbm", "r3_multitask_stack_gbm"):
            assert all(first[r] < first[c] for c in cands), (track, r)
    # every (entry, config, fold) cell appears once
    keys = [(j["track"], j["entry"], j["config_index"], j["fold"]) for j in jobs]
    assert len(keys) == len(set(keys))
    assert sum(1 for j in jobs if j["fold"] == "G2xTOP") == len([j for j in jobs if j["track"] == "T6"]) // 4


def test_configuration_count_is_346_cpu_configurations():
    cfg = ARMS.load_config()
    n = 0
    for track in ("T1", "T6"):
        es = ARMS.entries(cfg, track)
        n += sum((int(es[e]["configs"]) if e in GRID._FAMILY else 1) for e in H.CPU_ENTRIES[track])
    assert n == 346        # 259 on T1 (8 x 32 + 3 fixed) and 87 on T6 (5 x 16 + 7 fixed)


def _synthetic_pool(n=600, seed=0):
    rng = np.random.default_rng(seed)
    smi = ["CCO", "CCCO", "c1ccccc1", "CC(=O)O", "CCN", "ClCCl", "CCCCCC", "c1ccncc1", "OCC(O)CO", "CC(C)O"]
    s = rng.choice(smi, n)
    f = pd.DataFrame({"result_id": [f"r{i}" for i in range(n)], "test_cas": [str(smi.index(x)) for x in s],
                      "chem_smiles": s, "duration_h": rng.choice([24.0, 48.0, 72.0, 96.0], n),
                      "duration_band": "w24_96", "latin_name": rng.choice(["a", "b", "c"], n),
                      "class": "Actinopterygii", "taxon_group": "fish", "endpoint_norm": "LC50",
                      "holdout_unit": [smi.index(x) // 2 for x in s], "log10_conc_mol_L": rng.normal(size=n)})
    for c in (*H.CONDITION_CATEGORICAL, "reference_number", "chem_structure_class"):
        f[c] = "x"
    for c in H.CONDITION_NUMERIC:
        f[c] = 1.0
    for j in range(4):
        f[f"emb_{j}"] = rng.normal(size=n).astype(np.float32)
    f.attrs["split_sha256"] = "a" * 64
    return f


def test_context_builds_folds_and_caches_one_block_per_fold():
    ctx = D.Context(_synthetic_pool(), {"cache_key": "k", "repo_id": "r", "embedding_dim": 4,
                                        "unmatched_rows": 0}, {"pins_sha256": "p" * 64}, ARMS.load_config())
    assert set(ctx.folds["T1"]) == {"G0", "G1", "G2", "G3"}
    assert set(ctx.folds["T6"]) == {"S1", "S2", "S3", "G2xTOP"}
    b1 = ctx.block("T1", "G0")
    assert ctx.block("T1", "G0") is b1 and ctx.block("T1", "G1") is not b1
    assert ctx.five["grand_total"] == 550 and ctx.emb_cols == [f"emb_{j}" for j in range(4)]
