#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Train one SatWQ-Atlas network: one variant, seed unit and init (orbit_round3_amendment.md §2.3, §8).

A real run checks the following, in order, and refuses on the first failure:
1. the round-3 lead stamp (``orbit_v3.stamp``);
2. the pre-review code-pin entry of P3-1 (``orbit_v3.codepin``), which pins every file this run imports;
3. A0's base block, filled after the re-review (O7). ``atlas_train.resolve`` → ``orbit_v2.arm.resolve_config``
   enforces R-19 / R-02;
4. the built dev_v6a, with hashes and audit (``atlas_data.load_v6a``). Its build itself needed the lead's gate row
   (O3);
5. the SRF pins of every sensor in the rows (``srf``).

One process holds one GPU (home GPU 3 preferred) for ≤ ``budget_minutes``. A run that hits the budget writes a
checkpoint and exits 75, and the same command continues it.

Outputs, in ``sentinel_runs/orbit/v3/atlas/<variant>/u<unit>i<init>``:
- ``model.pt`` and ``network.json``;
- ``preds.npz``: mixtures for every row outside the fit cell;
- for main unit-0 networks, also ``preds_view_a_off.npz`` (A-d).

The script writes no validation number. Selection is scored by a separate script.

    python -B scripts/train/orbitv3_atlas.py --variant main --unit 0 --init 0
    python -B scripts/train/orbitv3_atlas.py --variant main --unit 0 --init 0 --smoke --smoke-base configs/orbit/satwq.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import pipeline as PL  # noqa: E402
from sentinel.models.orbit_v2 import devm as DM  # noqa: E402
from sentinel.models.orbit_v3 import atlas_data as AD  # noqa: E402
from sentinel.models.orbit_v3 import atlas_train as AT  # noqa: E402
from sentinel.models.orbit_v3 import codepin as CP  # noqa: E402
from sentinel.models.orbit_v3 import srf as SRF  # noqa: E402
from sentinel.models.orbit_v3 import stamp as ST3  # noqa: E402

EXIT_RESUME = 75
PLAN_REF = "docs/preregistration/orbit_round3_amendment.md §2.3, §8; lead rulings O3, O7, P3-1"
CONFIG = Path("configs/orbit_v3/atlas.yaml")
HOME_GPU = 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=sorted(AT.VARIANTS))
    ap.add_argument("--unit", type=int, required=True)
    ap.add_argument("--init", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-base", default=None, help="smoke test: a v1 configuration file (repo-relative)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: smoke tests only")
    a = ap.parse_args(argv)
    if not a.smoke and (a.smoke_base or a.device != "cuda"):
        raise SystemExit("--smoke-base and --device cpu are for smoke tests")
    ST3.require_round3_stamp(f"orbitv3_atlas {a.variant} u{a.unit}i{a.init}")
    if not a.smoke:
        CP.require_code_pin(CP.ATLAS_ENTRY, what=f"Atlas {a.variant} u{a.unit}i{a.init}")
    cfg = AT.resolve(CONFIG, variant=a.variant, smoke=a.smoke, smoke_base=a.smoke_base)
    cfg.update({"unit": a.unit, "init": a.init})
    name = f"atlas_{a.variant}_u{a.unit}i{a.init}"
    run_dir = paths.run_dir("orbit", f"smoke/v3/{name}" if a.smoke else f"v3/atlas/{a.variant}/u{a.unit}i{a.init}")
    if (run_dir / "DONE").exists():
        print(f"{run_dir}: already complete")
        return 0
    if a.device == "cuda":
        from sentinel.core import gpu as G

        G.acquire_gpu(f"orbit_v3_{name}", prefer=HOME_GPU)   # SENTINEL_GPUS=2,3,4,5 (lead message 2026-12-08)
    import torch

    from sentinel.models.orbit import satwq as V1

    torch.set_num_threads(4)                     # host rule 2026-12-08: 4 threads per process
    device = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    t0 = time.time()
    part = len(list(run_dir.glob("part_*.json")))
    if not a.smoke:
        PL.log_config_tried("satwq_atlas", cfg, run_dir, "started" if part == 0 else "resumed")
    with TrainingRun(PL.WORKSTREAM, f"{'SMOKE/' if a.smoke else ''}orbit_round3_atlas/{name}_part{part}", config=cfg,
                     data=["orbit_dev_v5m", "orbit_dev_v6a"], plan_ref=PLAN_REF, iteration="round3",
                     artifacts_dir=str(run_dir)) as run:
        from sentinel.models.orbit import data as D

        base, _, _ = D.load_dev(DM.BASE_VERSION)
        dev, pix, feats, _ctx, info = DM.load(None, base=base)
        v6 = AD.load_v6a()
        table = SRF.centroids()
        voc = SRF.band_vocab(table) if cfg["band_mode"] == "onehot" else None
        tab = AD.assemble(dev, pix, v6, table, voc=voc)
        tab.meta["k4_dropped"] = v6["info"].get("k4_dropped_targets", [])
        tab.meta["voc"] = voc
        norm4 = AT.v1_norm4(dev, pix, feats)
        run.note(f"dev_v5m {info['sha256'][DM.TABLE][:12]}; dev_v6a build {v6['info']['build_row']}; "
                 f"rows {len(tab.df)} (aq {tab.meta['n_aq']})")
        smoke_n = 500 if a.smoke else None
        res = AT.train_network(cfg, tab, norm4, unit=a.unit, init=a.init, device=device, run_dir=run_dir,
                               pretrain_cache=paths.run_dir("orbit", "smoke/v2/pretrain" if a.smoke else "v2/pretrain"),
                               smoke_n_fit=smoke_n, max_seconds=cfg["budget_minutes"] * 60 - (time.time() - t0))
        cl = res["cells"]
        run.metric("n_params", V1.n_params(res["model"]))
        run.metric("n_fit", int(cl["fit_used"].sum()))
        run.metric("n_inner", int(cl["inner"].sum()))
        PL.write_json(run_dir / f"part_{part}.json", {"history": res["history"], "pretrain": res["pretrain"],
                                                      "complete": res["complete"], "seconds": time.time() - t0})
        if not res["complete"]:
            print(f"NOT COMPLETE: rerun the same command to continue ({run_dir})")
            return EXIT_RESUME
        run.metric("best_epoch", res["history"]["best_epoch"])
        run.metric("inner_mdsa_select", res["history"]["best_inner"])     # inner cell = train role, not validation
        AT.save_network(run_dir / "model.pt", cfg, res, tab)
        out = np.flatnonzero(~cl["fit_used"]) if not a.smoke else np.flatnonzero(cl["inner"])
        ys = np.full((len(out), len(res["targets"])), np.nan, np.float32)
        variants = {"preds.npz": {}}
        if a.variant == "main" and a.unit == 0:
            variants["preds_view_a_off.npz"] = {"view_a_off": True}
        for fname, sw in variants.items():
            ds = AD.AtlasSet(tab, out, ys, members_s2_only=cfg["s2_only"], onehot=cfg["band_mode"] == "onehot",
                             history_off=not cfg["history"], **sw)
            w, mu, sg = V1.predict_mixture(res["model"], ds, device, res["y_mean"], res["y_std"])
            np.savez_compressed(run_dir / fname, kind=tab.df.kind.to_numpy()[out].astype(str),
                                key=tab.df.key.to_numpy()[out].astype(str), w=w, mu=mu, sg=sg,
                                targets=np.array(res["targets"]))
        PL.write_json(run_dir / "network.json", {
            "variant": a.variant, "unit": a.unit, "init": a.init, "seed": res["seed"], "targets": res["targets"],
            "selectable": bool(cfg["selectable"]), "config_hash": AT.ARM.config_hash(cfg), "smoke": bool(a.smoke),
            "dev_v6a_build_row": v6["info"]["build_row"], "best_epoch": res["history"]["best_epoch"],
            "n_prediction_rows": int(len(out)), "n_transferred": res["n_transferred"]})
        if not a.smoke:
            PL.log_config_tried("satwq_atlas", cfg, run_dir, "completed", {"unit": a.unit, "init": a.init})
        (run_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    print(f"DONE {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
