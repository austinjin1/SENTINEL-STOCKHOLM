#!/usr/bin/env python
"""M2 SENTINEL-Orbit round 3: O44 items 2-4 on the written Test-L comparator bundle (2026-12-14).

A thin driver over the reviewed, pinned functions of ``orbit_r3_m2l_comparators.py`` (code pin 592a91580e16, stamp
79fd5fea4b0b); it computes nothing of its own:

1. the bundle ``sentinel_runs/orbit/v3/comparators_L`` is checked (O45): its SHA256SUMS file is at the accepted sha256
   (``EXPECT_SUMS``), every listed file verifies, its val_preds.npz is at ``EXPECT_VAL_PREDS`` (the dry run's,
   byte-identical) and its parity.json passed in mode "write";
2. K2's comparators on the Atlas table are formed from sha-verified predictions (``k2_comparators_verified``: the
   bundle's GBM bags at their expected bag sha256, K2's stored MDN_B member files at K2's recorded sha256, R-10
   re-formed), and K2's Atlas unit predictions are checked against K2's record (``k2_units_verified``);
3. O44 item 2: ``plan_o44_rows`` -- the deterministic chl-a gbm_hist bag and the re-formed R-10 on the K2 chl-a cell;
4. O44 item 3: ``o44_recheck`` -- K2's rule on every K2 comparator with the deterministic bag;
5. O44 item 4 / O42 re-exam: ``o44_recheck`` again with the reviewer's O42 touched rows excluded
   (``load_o42_exclusions``, file sha256 fixed).

Rows read: development rows only (the table is refused if any role is test or any row is a Test-L id, as the
bundle's own ``guard_table`` / ``BL.predict(refuse_ids=...)``). Labels read: the K2 cell's validation labels only.

Modes:
- ``--plan --out DIR``: scratch only; writes ``o44.json`` there and prints it. No registry row.
- ``--register``: requires a code pin of this script and a round-3 stamp; refuses if any ``m2l_o44_k2cell_mdsa`` row
  exists or the record exists; writes the record (0444) to ``RECORD`` and registers the two O44 rows. Run once.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from sentinel.core import paths  # noqa: E402

SCRIPT_REL = "scripts/adhoc/orbit/orbit_r3_m2l_o44.py"
CMP_REL = "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py"
CMP_SCRIPT = REPO / CMP_REL
# the code pin covers this driver AND the comparator script's import closure (it is loaded by path, so a static
# closure of this file alone would not reach cmp_bundle_l, the selection module's imports, etc.)
PIN_ENTRIES = (SCRIPT_REL, CMP_REL)
CMP_SCRIPT_SHA256 = "2dd186941ffc522b0d02ea4f31060dafa03fa461922b186fc8003102dfab9cd9"   # pin 592a91580e16
# O45 (orbit_round3_lead_ruling_o45_bundle_acceptance_20261214.md, row 3ad07af16478): the accepted bundle's final
# SHA256SUMS, and its val_preds.npz, byte-identical to the dry run's (dry3).
EXPECT_SUMS = "8a817e6b97e9266de5d1fd93c37a517a99fc713aa6b080452003e7b815668601"
EXPECT_VAL_PREDS = "f394936764ab48b36f468cbe601661a4de05249e4a6e7abb3f5cb40efe2cdebc"
RECORD = paths.RUNS_ROOT / "orbit" / "round3" / "m2l_o44_recheck_20261214.json"
O44_METRIC = "m2l_o44_k2cell_mdsa"


class O44Error(RuntimeError):
    pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_cmp(path: Path = CMP_SCRIPT, sha: str = CMP_SCRIPT_SHA256):
    """The pinned comparator script as a module, at its pinned sha256."""
    got = sha256_file(path)
    if got != sha:
        raise O44Error(f"{path}: sha256 {got[:12]}…, the pinned script is {sha[:12]}…")
    spec = importlib.util.spec_from_file_location("orbit_r3_m2l_comparators_pinned", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_bundle(C, out: Path, expect_sums: str | None = None, expect_val_preds: str | None = None) -> dict:
    """The written bundle (O45): SHA256SUMS at the accepted sha256 (default :data:`EXPECT_SUMS`), every listed file
    verified, val_preds.npz at the dry run's sha256 (default :data:`EXPECT_VAL_PREDS`), parity.json passed."""
    BL = C.BL
    expect_sums = EXPECT_SUMS if expect_sums is None else expect_sums
    expect_val_preds = EXPECT_VAL_PREDS if expect_val_preds is None else expect_val_preds
    sums = Path(out) / BL.SUMS
    if not sums.is_file():
        raise O44Error(f"{out}: no SHA256SUMS; the bundle is not finished")
    got = sha256_file(sums)
    if got != expect_sums:
        raise O44Error(f"{sums}: sha256 {got[:12]}…, the accepted bundle's is {expect_sums[:12]}…")
    ver = BL.verify_sha256sums(out)
    vp = Path(out) / "val_preds.npz"
    vp_sha = sha256_file(vp) if vp.is_file() else None
    if vp_sha != expect_val_preds:
        raise O44Error(f"{vp}: sha256 {str(vp_sha)[:12]}…, the dry run's is {expect_val_preds[:12]}…")
    par = json.loads((Path(out) / "parity.json").read_text())
    if not par.get("passed") or par.get("mode") != "write":
        raise O44Error(f"{out}/parity.json: the write did not pass")
    return {"sha256sums_sha256": got, "n_files_verified": len(ver), "val_preds_sha256": vp_sha, "parity_passed": True,
            "ruling": "O45 (row 3ad07af16478)"}


def compute(C, out: Path) -> tuple[dict, list[dict]]:
    """The O44 record and the two O44 registry rows (``log_result`` kwargs), from the pinned functions only."""
    from sentinel.models.orbit_v3 import stamp as ST3

    ST3.require_round3_stamp("orbit_r3_m2l_o44: O44 items 2-4 on the K2 cell")
    bundle = check_bundle(C, out)
    selection = C.load_k2_selection()
    SEL = C.load_selection_module()
    testl = C.load_testl_ids()
    k2 = C.load_k2_json()
    dev, pix, v6, tab = C.load_table()
    gi = C.guard_table(tab, testl)
    log(f"table {gi['n_rows']} rows, roles {gi['roles']}; Test-L clear; predicting the bundle")
    res = C.BL.predict(out, tab, dev=dev, pix=pix, refuse_ids=testl)
    comps = C.k2_comparators_verified(SEL, tab, res, selection, k2)
    units = C.k2_units_verified(SEL, tab, k2)
    cell = SEL.landsat_cell(tab.df)
    y = {t: tab.y_log[:, tab.targets.index(t)] for t in C.TARGETS}
    extra = {"script": SCRIPT_REL, "script_sha256": sha256_file(REPO / SCRIPT_REL),
             "cmp_script_sha256": CMP_SCRIPT_SHA256, "cmp_code_pin_row": "592a91580e16",
             "cmp_code_pin_stamp_row": "79fd5fea4b0b", "bundle_sha256sums_sha256": bundle["sha256sums_sha256"]}
    rows = C.plan_o44_rows({"gbm_hist": comps["chla"]["gbm_hist"], "r10": comps["chla"]["r10"]}, y["chla"], cell,
                           k2, extra=extra)
    rc = C.o44_recheck(SEL, units, comps, y, cell)
    kind, key = tab.df.kind.to_numpy(str), tab.df.key.to_numpy(str)
    excl = C.load_o42_exclusions()
    rx = C.o44_recheck(SEL, units, comps, y, cell, kind=kind, key=key, exclude=excl)
    record = {"o44_rows": [{k: r[k] for k in ("model", "target", "metric", "value", "n")} | {
                  "k2_value": r["extra"]["k2_value"], "pred_sha256_labelled_rows": r["extra"]["pred_sha256_labelled_rows"]}
                           for r in rows],
              "o44_recheck": rc, "o42_reexam": {**rx, "n_exclusions_listed": len(excl),
                                                "o42_file_sha256": C.O42_TOUCHED_SHA256},
              "passed": bool(rc["passed"] and rx["passed"]), "bundle": bundle, "guard": gi, "extra": extra,
              "disclosure": C.O44_DISCLOSURE}
    return record, rows


def write_record(p: Path, record: dict, C) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=1, default=C._jsonable))
    os.chmod(p, 0o444)


def main(argv=None, *, registry_path=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="scratch only: write o44.json into --out, no registry row")
    g.add_argument("--register", action="store_true", help=f"write {RECORD} and register the two O44 rows (once)")
    ap.add_argument("--out", type=Path, help="--plan: the scratch directory")
    a = ap.parse_args(argv)
    from sentinel.core.registry import log_result, read_registry

    if a.register:
        from sentinel.models.orbit_v3 import codepin as CP

        CP.require_code_pin(PIN_ENTRIES, what="orbit_r3_m2l_o44 --register", registry_path=registry_path)
        if a.out is not None:
            raise O44Error("--register writes only the fixed record")
        if RECORD.exists():
            raise O44Error(f"{RECORD} exists; O44 is registered once")
        if any(r.get("metric") == O44_METRIC for r in read_registry(registry_path)):
            raise O44Error(f"a {O44_METRIC} row exists; O44 is registered once")
        dest = RECORD
    else:
        if a.out is None:
            raise O44Error("--plan needs --out (scratch)")
        dest = Path(a.out).resolve() / "o44.json"
        if paths.RUNS_ROOT.resolve() in dest.parents or paths.REPO_ROOT.resolve() in dest.parents:
            raise O44Error(f"--plan writes only to scratch, never under {paths.RUNS_ROOT} or the repo")
    C = load_cmp()
    record, rows = compute(C, C.OUT_REAL)
    record["mode"] = "register" if a.register else "plan"
    write_record(dest, record, C)
    print(json.dumps({k: record[k] for k in ("o44_rows", "passed")}, indent=1, default=C._jsonable))
    if not a.register:
        log(f"plan: {dest}; no registry row")
        return 0
    ids = []
    for kw in rows:
        if registry_path is not None:
            kw = {**kw, "registry_path": registry_path}
        r = log_result(**kw)
        ids.append(r["id"] if isinstance(r, dict) else r)
    log(f"registered {ids}; record {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
