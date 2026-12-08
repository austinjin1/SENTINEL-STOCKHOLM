# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""TF25 review F5 and the lead's ruling of 2026-12-08: exclude every TF25 water body that holds a reserved-block row.

    nice -n 10 python -B scripts/data/lite_tf25_reserved_exclusion.py       # CPU; keys and roles only, no label

**Why.**
- Entry 23 §23.2 and F2(c) drop the Test-N, `test_time_n` and `test_p2` water bodies.
- The stamped `tf25.stratum_of` tests `train` and `val` first. A water body that holds a train or val chip AND a
  reserved chip therefore became `known_tf25` or `dev_tf25` instead of being dropped.
- The lead ruled: exclude all of them from every scored TF25 population. This is done in `tf25_look.look_rows`; the
  stamped `tf25.py` and the lock are not edited.

**How.** The script recomputes, keys only, the water-body grouping of `tf25.build_plan`:
- every Lite site, every P2 lock site and every TF25 site of the locked pairs;
- the frozen `water_body_groups` with HydroLAKES ids;
- the national-2b chip roles of Lite sites, plus the P2 lock roles.

It checks that every TF25 site maps to the same water body as in `pairs_locked.parquet`. It then lists the TF25 water
bodies whose role set meets {`test_n`, `test_time_n`, `test_p2`}. The test_time_n count is reported separately
because the ruling names it.

Output: `docs/preregistration/lite_tf25_reserved_exclusion.json` (written once), plus one registry row.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(4)

import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.lite import data as D  # noqa: E402
from sentinel.models.litev2 import p2 as P2  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402
from sentinel.models.litev2 import tf25 as TF  # noqa: E402

OUT = paths.REPO_ROOT / "docs" / "preregistration" / "lite_tf25_reserved_exclusion.json"
RESERVED = ("test_n", "test_time_n", "test_p2")
PAIRS_SHA = "aed1ff47a03b82a4aa1ed8fab0dddbaf812e2203a3a98eadd847a652cec1345f"


def main() -> int:
    stamp.require_stamp("lite_r3dec TF25 reserved-block exclusion (keys and roles only)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists; it is written once")
    f_pairs = TF.out_dir() / "pairs_locked.parquet"
    if TF.sha256_file(f_pairs) != PAIRS_SHA:
        raise SystemExit("pairs_locked.parquet differs from entry 23 §23.12")
    with R.training_run("lite_r3dec/tf25_reserved_exclusion", {"reserved_roles": list(RESERVED),
                        "code_pin_sha256": pin_sha}, paths.run_dir("lite", "r3dec_tf25_exclusion")) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        t0 = time.time()
        pairs = pd.read_parquet(f_pairs, columns=["site_id", "item_id", "lat", "lon", "site_class", "huc8", "wb",
                                                  "stratum"])
        cols = ["site_id", "lat", "lon", "name", "site_class", "huc8"]
        tsite = pairs.drop_duplicates("site_id")[["site_id", "lat", "lon", "site_class", "huc8"]].copy()
        names = pd.read_parquet(paths.processed("wqp_discrete") / "_stations.parquet", columns=["site_id", "name"])
        tsite["name"] = tsite["site_id"].map(names.drop_duplicates("site_id").set_index("site_id")["name"]).fillna("")
        lite, p2s = P2.lite_sites(), TF.p2_sites()
        allsites = pd.concat([lite[cols].assign(src="lite"), p2s[cols].assign(src="p2"),
                              tsite[cols].assign(src="tf25")], ignore_index=True)
        allsites["name"] = allsites["name"].fillna("")
        allsites = allsites.drop_duplicates("site_id").reset_index(drop=True)
        hylak = D.hydrolakes_ids(allsites, use_cache=False)
        wb = D.water_body_groups(allsites, TF.WB_PARAMS["radius_km"], TF.WB_PARAMS["name_km"], hylak)
        allsites["wb"] = allsites["site_id"].map(wb)
        lroles = TF.lite_site_roles()
        p2role = dict(zip(p2s["site_id"], p2s["p2_role"]))
        allsites["roles"] = [set(lroles.get(a, set())) | ({p2role[a]} if a in p2role else set())
                             for a in allsites["site_id"]]
        # water-body labels follow input order (connected-component numbering), so the PARTITION is compared:
        # every locked TF25 water body must be exactly one recomputed group, and the reverse
        locked = pairs.drop_duplicates("site_id").set_index("site_id")["wb"].astype(str)
        again = allsites.set_index("site_id")["wb"].reindex(locked.index).astype(str)
        m = pd.DataFrame({"locked": locked, "again": again})
        if m["again"].isna().any() or (m.groupby("locked")["again"].nunique() != 1).any() \
                or (m.groupby("again")["locked"].nunique() != 1).any():
            raise SystemExit("the TF25 partition into water bodies is not reproduced")
        to_locked = m.drop_duplicates("again").set_index("again")["locked"]
        wb_roles = allsites.groupby("wb")["roles"].agg(lambda r: set().union(*r))
        tf_wb = sorted(set(locked))
        hit = {to_locked[w]: sorted(wb_roles[w] & set(RESERVED)) for w in to_locked.index
               if wb_roles[w] & set(RESERVED)}
        strata = pairs.drop_duplicates("site_id").groupby("wb")["stratum"].first()
        n_by_role = {r: sum(r in v for v in hit.values()) for r in RESERVED}
        by_stratum = {}
        for w in hit:
            by_stratum[str(strata[w])] = by_stratum.get(str(strata[w]), 0) + 1
        sites = pairs.drop_duplicates("site_id")
        rec = {"rule": "exclude every TF25 water body whose role set (tf25.build_plan grouping, recomputed keys-only) "
                       "meets {test_n, test_time_n, test_p2}; lead ruling of 2026-12-08 on review F5; entry 23 §23.2, "
                       "F2(c)",
               "reserved_roles": list(RESERVED), "pairs_sha256": PAIRS_SHA,
               "grouping_reproduced": "partition of the TF25 sites identical (labels follow input order)", "n_tf25_water_bodies": len(tf_wb),
               "water_bodies": sorted(hit), "roles_of_excluded": hit,
               "counts": {"water_bodies": len(hit), "by_reserved_role": n_by_role, "by_locked_stratum": by_stratum,
                          "sites": int(sites["wb"].astype(str).isin(set(hit)).sum()),
                          "pairs": int(pairs["wb"].astype(str).isin(set(hit)).sum())},
               "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "code_pin": Path(pin).name,
               "code_pin_sha256": pin_sha, "seconds": round(time.time() - t0)}
        fd = os.open(OUT, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as fh:
            json.dump(rec, fh, indent=1)
        sha = TF.sha256_file(OUT)
        row = log_result(workstream=X.WS, experiment="lite_r3dec/tf25_reserved_exclusion",
                         model="tf25_reserved_water_bodies", metric="n_water_bodies_excluded",
                         value=float(len(hit)), split="keys and roles only (no label)", n=len(tf_wb),
                         artifacts=[str(OUT)],
                         notes="Review F5 / lead ruling 2026-12-08: TF25 water bodies holding a reserved-block "
                               "(Test-N, test_time_n, test_p2) row; excluded from every scored TF25 population.",
                         extra={**X.pre_review_extra(pin, pin_sha), "sha256": sha, "counts": rec["counts"]})
        log(f"excluded {len(hit)} of {len(tf_wb)} TF25 water bodies: {rec['counts']}; sha {sha}; row {row['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
