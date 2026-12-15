#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead ruling item 3 (``docs/preregistration/microbe_round3_lead_ruling_f1_holm_20261215.md``, stamped in registry row
190e5cf3ed91): ``label_eligible`` recomputed with the strongest-simple-baseline (SSB) family at a FIXED size.

At the look, the scorer (``scripts/eval/microbe_final.py``, ``sentinel/models/microbe/geo_look.py``) runs Holm for the
SSB comparison over the hypotheses that have a finite p-value. ``prefit_extra.py`` is not edited (I-08). This script
fixes the family size:
* H-M3: m = 14, i.e. 2 routes × the 7 targets outside ``seed_rule.DESCRIPTIVE``.
* H-GEO: m = 8, i.e. the GEO targets.
A hypothesis whose row is missing, or whose SSB p-value is missing or not finite, enters at p = 1 per unit, so it is
not rejected and m does not shrink.

INPUT: ONLY the look's logged registry rows. These are the per-target ``r2`` decision rows of
``M3/test/{timeout,reserve}`` and ``M3/test/geo``, and from them only these fields: ``vs_strongest_simple_baseline``
(``p_site``, ``p_domain`` and ``diff``), ``passes_all_refs``, ``b4_seeds.pass`` and the scorer's own
``label_eligible``. It reads no labels, no predictions and no data files.

RULE (unchanged from the scorer except for the fixed m):
    label_eligible = passes_all_refs AND SSB holm_both (fixed m; both units rejected and diff > 0) AND b4_seeds.pass.
A descriptive target, or a target with no logged row, is not eligible.

OUTPUT: one registry row (metric ``label_eligible_ssb_m_fixed``), written to the registry it read (review F-a: no
separate destination, so a sandbox's rows can never reach the project registry). On the project registry it runs only
after the look: the decision rows' ``freeze_sha256`` must be the sha256 of ``docs/preregistration/FREEZE_microbe.json``
and the look's ``SCORED.json`` must exist. Its value is the number of eligible hypotheses over
both families, and ``extra`` holds the full recomputation, the scorer's values and every difference.
``--dry-run`` prints the record and logs nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentinel.core import paths                                  # noqa: E402
from sentinel.core.registry import log_result, read_registry      # noqa: E402
from sentinel.core.runlog import TrainingRun                      # noqa: E402
from sentinel.data.microbe_geo import GEO_TARGETS                 # noqa: E402
from sentinel.eval.bootstrap import holm_bonferroni               # noqa: E402
from sentinel.models.microbe.design import TARGET_NAMES           # noqa: E402
from sentinel.models.microbe.seed_rule import DESCRIPTIVE         # noqa: E402

RULING_ROW = "190e5cf3ed91"
RULING_FILE = "docs/preregistration/microbe_round3_lead_ruling_f1_holm_20261215.md"
METRIC = "label_eligible_ssb_m_fixed"
WORKSTREAM = "M3-microbe"
ALPHA = 0.05
ROUTES = ("timeout", "reserve")
HM3_M, GEO_M = 14, 8


def families() -> dict:
    """{family: {key: (split, target)}}. The keys are fixed by the protocol, not by the rows found."""
    hm3 = {f"{r}|{t}": (f"M3/test/{r}", t) for r in ROUTES for t in TARGET_NAMES if t not in DESCRIPTIVE}
    geo = {t: ("M3/test/geo", t) for t in GEO_TARGETS if t not in DESCRIPTIVE}
    if len(hm3) != HM3_M or len(geo) != GEO_M:
        raise SystemExit(f"family sizes {len(hm3)}/{len(geo)} are not the ruled {HM3_M}/{GEO_M}")
    return {"H-M3": hm3, "H-GEO": geo}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def decision_rows(rows: list, look: str) -> dict:
    """{(split, target): row} for the look's per-target r2 decision rows. A duplicate is refused, as are rows from
    two different freezes."""
    splits = {f"{look}/{r}" for r in ROUTES} | {f"{look}/geo"}
    out, freezes = {}, set()
    for r in rows:
        if r.get("workstream") != WORKSTREAM or r.get("experiment") != look or r.get("metric") != "r2":
            continue
        if r.get("split") not in splits:
            continue
        key = (r["split"].replace(look, "M3/test", 1), r.get("target"))
        if key in out:
            raise SystemExit(f"two decision rows for {key}: {out[key]['id']}, {r['id']}")
        out[key] = r
        freezes.add((r.get("extra") or {}).get("freeze_sha256"))
    if not out:
        raise SystemExit(f"no decision rows of look {look} in the registry")
    if len(freezes) != 1:
        raise SystemExit(f"the decision rows come from {len(freezes)} freezes: {sorted(map(str, freezes))}")
    return out


def recompute(rows: list, look: str = "M3/test", alpha: float = ALPHA) -> dict:
    """The fixed-m recomputation from the registry rows alone."""
    dec = decision_rows(rows, look)
    out = {"look": look, "alpha": alpha, "freeze_sha256": next(iter(dec.values()))["extra"].get("freeze_sha256"),
           "families": {}}
    for fam, keys in families().items():
        pv = {"site": {}, "domain": {}}
        filled = {"site": [], "domain": []}
        info = {}
        for k, sk in keys.items():
            row = dec.get(sk)
            ex = (row or {}).get("extra") or {}
            ssb = ex.get("vs_strongest_simple_baseline")
            ssb = ssb if isinstance(ssb, dict) else {}
            for u in ("site", "domain"):
                p = ssb.get(f"p_{u}")
                if _finite(p):
                    pv[u][k] = float(p)
                else:
                    pv[u][k] = 1.0
                    filled[u].append(k)
            info[k] = {"row": (row or {}).get("id"), "diff": ssb.get("diff") if _finite(ssb.get("diff")) else None,
                       "passes_all_refs": bool(ex.get("passes_all_refs")),
                       "b4_pass": bool((ex.get("b4_seeds") or {}).get("pass")),
                       "scorer_label_eligible": bool(ex.get("label_eligible")) if row else None,
                       "scorer_ssb_holm_both": ssb.get("holm_both")}
        rej = {u: holm_bonferroni(pv[u], alpha=alpha) for u in pv}
        for k, v in info.items():
            v["p_site"], v["p_domain"] = pv["site"][k], pv["domain"][k]
            v["ssb_holm_both_m_fixed"] = bool(rej["site"][k] and rej["domain"][k]
                                              and v["diff"] is not None and v["diff"] > 0)
            v["label_eligible"] = bool(v["row"] and v["passes_all_refs"] and v["ssb_holm_both_m_fixed"]
                                       and v["b4_pass"])
        eligible = sorted(k for k, v in info.items() if v["label_eligible"])
        scorer = sorted(k for k, v in info.items() if v["scorer_label_eligible"])
        out["families"][fam] = {
            "m": len(keys), "complete": not (filled["site"] or filled["domain"]),
            "filled_as_not_rejected": filled, "eligible": eligible, "scorer_eligible": scorer,
            "differs_from_scorer": sorted(set(eligible) ^ set(scorer)), "hypotheses": info}
    out["n_eligible"] = sum(len(f["eligible"]) for f in out["families"].values())
    return out


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--look", default="M3/test")
    ap.add_argument("--registry", default=None, help="registry to read and write (default: the project registry)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    src = Path(a.registry) if a.registry else paths.REGISTRY_PATH
    dst = src                                           # review F-a: written only where it was read
    rows = read_registry(src)
    res = recompute(rows, a.look)
    if not a.dry_run and src.resolve() == Path(paths.REGISTRY_PATH).resolve():
        from sentinel.models.microbe import testlook as TL      # constants and paths only; nothing is scored

        freeze = ROOT / "docs" / "preregistration" / TL.FREEZE_NAME
        if not freeze.is_file() or sha_file(freeze) != res["freeze_sha256"]:
            raise SystemExit("the decision rows are not from the written FREEZE_microbe.json")
        if not (TL.look_dir(a.look) / "SCORED.json").is_file():
            raise SystemExit(f"look {a.look} is not scored (no SCORED.json)")
    if any(r.get("metric") == METRIC and r.get("experiment") == a.look
           and (r.get("extra") or {}).get("freeze_sha256") == res["freeze_sha256"] for r in read_registry(dst)):
        raise SystemExit(f"{METRIC} for this look and freeze is already in {dst}")
    cfg = {"look": a.look, "registry_read": str(src), "registry_written": str(dst), "alpha": ALPHA,
           "m": {"H-M3": HM3_M, "H-GEO": GEO_M}, "script_sha256": sha_file(__file__), "ruling_row": RULING_ROW}
    summary = {f: {k: res["families"][f][k] for k in ("complete", "eligible", "scorer_eligible", "differs_from_scorer",
                                                      "filled_as_not_rejected")} for f in res["families"]}
    print(json.dumps(summary, indent=1))
    if a.dry_run:
        print("dry run: nothing logged")
        return 0
    with TrainingRun(WORKSTREAM, "microbe_round3:ssb_label_eligible", config=cfg, iteration="round3",
                     plan_ref=f"lead ruling item 3 ({RULING_FILE}; stamp {RULING_ROW})") as run:
        row = log_result(workstream=WORKSTREAM, experiment=a.look, model="ssb_label_eligible_m_fixed",
                         metric=METRIC, value=float(res["n_eligible"]), split=f"{a.look}/ssb_m_fixed",
                         config=cfg, registry_path=dst,
                         notes=f"label_eligible recomputed with the SSB family fixed at m={HM3_M} (H-M3) and "
                               f"m={GEO_M} (H-GEO); missing or non-finite p enters at 1; ruling {RULING_ROW}",
                         extra={"ruling_row": RULING_ROW, "ruling_file": RULING_FILE, **res})
        run.metric("n_eligible", float(res["n_eligible"]))
    print("logged", METRIC, res["n_eligible"], row["id"], "->", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
