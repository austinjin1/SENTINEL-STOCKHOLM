#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write the M2S/test freeze candidate ``docs/preregistration/orbit_S_freeze_candidate.json`` (arch-v2 amendment §5;
lead rulings R-17, R-18b, R-20, R-23, C-1; round-3 rulings O27..O36; lead rulings by message 2026-12-09..14).

The candidate never unlocks a protected row; only the lead writes ``FREEZE_orbit_S.json`` from it. Every entry is
read from a file already written and reviewed, and checked here:
- the §1.6 outcome and the binding counts from the written split report (a32520bd…) and its flag file (dc6d87c5…);
- ``power_status`` and the R-18b per-(target, arm) entry from the stamped power run (stamp row 3d929d5e78e7):
  ``status.json`` and ``power_S.csv`` of orbit_power_S_dev_v5m, each flag re-derived from MDE80 > -val_diff;
- v1: ``FREEZE_orbit.json`` checkpoints and weight hashes verbatim; v2 = arm A0, its 9 networks ``v2@u{u}i{i}``;
- comparators: the finalize of 2026-12-09 (``SHA256SUMS`` 11cd2682…), selection 2026-12-09 (e8b8d63c…);
- conformal offsets (v1, v2) 36563d4a…; the dev_v5m manifest e6807cac…; the 9 cached SSL pretrain networks;
- content pins of every DATA_PIN_SPECS entry (computed here), compared with the 12 pins shared with the v1 freeze;
- the third-party environment pin (``guard.environment_pin``, the v1 ENV_FLOOR form);
- the scoring-code hash over the import closure, computed last.
Nothing protected is read. Without ``--write`` the candidate is printed; with it, it is written once (0444).

    python -B scripts/adhoc/orbit/orbit_r3_m2s_candidate.py [--write]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import guard as G1  # noqa: E402
from sentinel.models.orbit import split as SP  # noqa: E402
from sentinel.models.orbit_v2 import claims as CL  # noqa: E402
from sentinel.models.orbit_v2 import lookextra as LX  # noqa: E402
from sentinel.models.orbit_v2 import looks as LK  # noqa: E402
from sentinel.models.orbit_v2 import m7keys as M7  # noqa: E402
from sentinel.models.orbit_v2 import train as TR  # noqa: E402
from sentinel.models.orbit_v2 import units as U  # noqa: E402

RUNS = paths.RUNS_ROOT
SPLIT_REPORT = REPO / "docs/preregistration/orbit_split_report_dev_v5m.json"
SPLIT_REPORT_SHA = "a32520bd016a0657c714257f681c98d267fa82f6b9c385d9b11bff29291a328e"
FLAGS = REPO / "docs/preregistration/orbit_testS_scene_flags_dev_v5m.csv"
FLAGS_SHA = "dc6d87c5f888d9bd7d3b179d0fe732f971a0850ae0eee0c33379175322b4f3b8"
POWER_DIR = RUNS / "orbit/v2/orbit_power_S_dev_v5m"
POWER_SHA = {"status.json": "b6f105f594544499948b47b0c61dfc1873984f581431bbd5c02f6dec8c228843",
             "power_S.csv": "e63be1e75eaac84192cc40c0dc1a6a31a7d4ae437da113b00603558d07e728d3"}
POWER_STAMP_ROW = "3d929d5e78e7"
CMP_ROOT_REL = "orbit/v2/comparators/base"
CMP_SUMS_SHA = "11cd2682cf1f76516b1214298811ab0647ccff43a1a8c2951da9308238ee4dcd"
CMP_SELECTION_SHA = "e8b8d63c54b33ffb418b5dfd26a64599aeacf59746f24c79c80a5ac6013449b2"
CONFORMAL_REL = "orbit/v2/conformal/conformal_orbitv2_dev_v5m.json"
CONFORMAL_SHA = "36563d4af4f6963035cab9c1a5c809e032354547525d06497a89bcddea607834"
MANIFEST_SHA = "e6807cac8266af8baef3395010b20a58348b4f778ebfdad6d659cc1f091332a0"
V1_FREEZE_SHA = "81ccfa2a"                       # prefix of the lead-written v1 freeze (commit 5441881)
ARM, ARM_ROOT_REL = "a0", "orbit/v2"
SSL_DIR = RUNS / "orbit/v2/pretrain"
DATA_VERSION = "dev_v5m"
OUT = LK.CANDIDATE_FILE

RECORDS = {
    "test_s_lock": {"registry_row": "346b4cded788", "stamp_row": "aa6e349af192",
                    "file": "docs/preregistration/orbit_testS_lock_20261209.json"},
    "comparator_code_pin_row": "b472c113eef3", "o34_correction_row": "79969aab6b86",
    "power_stamp_row": POWER_STAMP_ROW, "code_pin_stamp_row": "e63da0118a7e",
    "v2_selection_row": "156efb5319a9", "a1_kill_row": "77cd2faf8442", "k2_passed_row": "1f4fd095dbd3",
    "units_provenance_note_row": "a462647d917b",
    "conformal_and_power_prediction_table_reproduction": {
        "table": "sentinel_runs/orbit/v2/power_input/val_preds_orbitv2_dev_v5m.parquet",
        "sha256": "0d64c73ad23509140b717bc30bdfe5f29ff3c9088bb435928004217a65f333f6",
        "reproduced_by": "scripts/eval/orbitv2_conformal.py 4ea15c10 with the look d45b0e30, 2026-12-14 05:56 dry run "
                         "(byte-identical table and offsets 36563d4a; review of the power input P-1 resolved)",
        "record": "sentinel_runs/orbit/v2/power_input/val_preds_repro_conformal_meta_20261214.json"},
    "reviews": ["docs/preregistration/reviews/orbit_v2_testrows_review_20261209.md",
                "docs/preregistration/reviews/orbit_v2_m2s_wiring_review_20261214.md",
                "docs/preregistration/reviews/orbit_r3_power_input_review_20261214.md",
                "docs/preregistration/reviews/orbit_v2_m2s_freeze_review_20261214.md"],
}
DISCLOSURES = [
    "O27: R-14a deviation — the arms' first validation numbers were registered before the comparator validation rows.",
    "O31: every selected MDN_B claim member is the joint head with a diagonal covariance per component (the released "
    "2022 MSI MDN uses a full covariance); it was the strongest MDN_B member on validation for its target, so it is "
    "not a weakened comparator.",
    "Secchi GBM round cap and clipped NDVI (rulings 08 disclosures).",
    "U-1: Atlas review reading (a) (Atlas is killed; no Atlas model is scored at M2S).",
    "units.py provenance note a462647d917b; orbitv2_units.py run with git_dirty=true (O28).",
    "Events omitted at M2S (O16 extends, O30 F2; no per-network calibrated event probabilities frozen); the MDN_B "
    "interval comparison is dropped; the E7 expanded comparator set is omitted (O30 F3).",
    "v1/v2 censored-row P(y ≤ DL) is reported as the share of mixture-median predictions ≤ DL, not the mixture CDF.",
    "The ISO8601 parsing defect in orbitv2_testS_keycounts.py affected only the 2026-11-10 preview counts, which "
    "decided nothing.",
    "Binding counts: the lock's keys-only per-target counts x the dev_v5m validation label-survival rate per target "
    "and source (Q1 rule b); AquaCorr chl-a survives at 0.075 (WQP preference), so the binding chl-a count is "
    "almost all WQP rows.",
    "H2-S Secchi, TSS and turbidity are descriptive under R-18 as written (stamp 3d929d5e78e7); Secchi's binding "
    "MDE80 (21.45) is set by location kNN alone.",
]
TIME_ORDERING = ("No M2/test or M2U/test output entered any v2 decision: A0's base block was filled and A0 trained "
                 "after the M2/test claim, and the v2 selection (A1 kill not passed, v2 = A0) applied the stamped "
                 "rule to validation numbers only. Every ruling made after the v1 results only narrows and rests "
                 "on the stamped texts or on counts. M2L/test (Test-L) runs only after the M2S seal; no Test-S "
                 "result informs any Test-L decision.")


_PROBE = r"""
import importlib.util, json, sys
repo = sys.argv[1]
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("orbitv2_test_s_probe", repo + "/scripts/eval/orbitv2_test_s.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import sentinel.models.orbit_v2.testrows  # noqa: F401
import torch
for a in json.loads(sys.argv[2]):
    m.S.load_pickle(a)
for c in json.loads(sys.argv[3]):
    torch.load(c, map_location="cpu", weights_only=False)
import pandas as pd
pd.to_datetime(pd.Series(["2019-06-01", "2020-07-02T10:00:00Z"]), format="mixed", utc=True)
std = set(sys.stdlib_module_names)
top = sorted({k.split(".")[0] for k in list(sys.modules) if k and not k.startswith("_")} - std - {"sentinel"})
print(json.dumps(top))
"""


def runtime_third_party(artifacts: list, checkpoints: list) -> list:
    """Fresh interpreter: import the look script and the protected-row loader, unpickle the comparator bundle,
    torch.load one v1 and one v2 network; the top-level third-party modules then in sys.modules (freeze review
    2026-12-14 F-1: the v1 F-6 rule)."""
    out = subprocess.run([sys.executable, "-B", "-c", _PROBE, str(REPO), json.dumps([str(a) for a in artifacts]),
                          json.dumps([str(c) for c in checkpoints])], capture_output=True, text=True, check=True,
                         cwd=str(REPO), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return json.loads(out.stdout.strip().splitlines()[-1])


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def need(path: Path, want: str, what: str) -> str:
    got = sha(path)
    if not got.startswith(want):
        raise SystemExit(f"{what} {path}: sha256 {got[:12]} != {want[:12]}")
    return got


def load_test_s():
    spec = importlib.util.spec_from_file_location("orbitv2_test_s_ro", REPO / "scripts/eval/orbitv2_test_s.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def under_powered_entry(res: pd.DataFrame, expected: dict) -> dict:
    """R-18b per (family, target, arm) from the stamped power table: MDE80 and the arm's validation gain (-val_diff)
    per claim comparator; the flag re-derived and checked against the table's own flags."""
    out = {}
    for fam, targets in expected.items():
        out[fam] = {}
        for t, arms in targets.items():
            out[fam][t] = {}
            for arm in arms:
                g = res[(res.family == fam) & (res.target == t) & (res.arm == arm)]
                if g.empty or g.comparator.duplicated().any():
                    raise SystemExit(f"power table: no or repeated rows for {fam}/{t}/{arm}")
                mde = {r.comparator: float(r.mde80_test) for r in g.itertuples()}
                gain = {r.comparator: float(-r.val_diff) for r in g.itertuples()}
                flag = any(mde[c] > gain[c] for c in mde)
                if flag != bool(g.underpowered_at_val_gain.astype(bool).any()):
                    raise SystemExit(f"power table flag disagrees with MDE80 > gain for {fam}/{t}/{arm}")
                out[fam][t][arm] = {"under_powered": flag, "mde80": mde, "val_gain": gain}
    return out


def build() -> dict:
    TS = load_test_s()
    # ---- §1.6 and counts
    need(SPLIT_REPORT, SPLIT_REPORT_SHA, "split report")
    need(FLAGS, FLAGS_SHA, "scene flags")
    rep = json.loads(SPLIT_REPORT.read_text())
    if rep.get("mode") != "write" or rep["scene_flags"]["sha256"] != FLAGS_SHA:
        raise SystemExit("the split report is not the written one, or names another flag file")
    primary = rep["test_s_primary_cell"]
    # ---- power (stamped)
    for f, w in POWER_SHA.items():
        need(POWER_DIR / f, w, "power output")
    st = json.loads((POWER_DIR / "status.json").read_text())
    if st["test_s_primary_cell"] != primary or st["sha256"]["counts_json"] != SPLIT_REPORT_SHA:
        raise SystemExit("the power run was not made on the written split report's primary cell")
    power_status = st["status"]
    for fam, ts in power_status.items():
        for t, s in ts.items():
            if s["status"] not in CL.STATUSES:
                raise SystemExit(f"power status {fam}/{t}: {s['status']!r}")
    expected = TS.expected_endpoints(has_track_n=False)
    up = under_powered_entry(pd.read_csv(POWER_DIR / "power_S.csv"), expected)
    # ---- v1
    v1f = json.loads(LK.V1_FREEZE_FILE.read_text())
    v1_sha = need(LK.V1_FREEZE_FILE, V1_FREEZE_SHA, "v1 freeze")
    # ---- v2 (A0) networks and SSL
    weights = {}
    for u in TR.UNITS:
        for i in TR.INITS:
            weights[f"v2@u{u}i{i}"] = G1.artifact_sha256(U.network_dir(RUNS / ARM_ROOT_REL, ARM, u, i) / "model.pt")
    ssl = sorted(SSL_DIR.glob("v1_pretrained_*.pt"))
    if len(ssl) != 9:
        raise SystemExit(f"{SSL_DIR}: {len(ssl)} cached SSL networks, not 9")
    ssl_sha = {f.name: sha(f) for f in ssl}
    # ---- comparators, conformal, flags
    croot = RUNS / CMP_ROOT_REL
    weights["comparators"] = TS.S.verify_sums(croot)
    if weights["comparators"] != CMP_SUMS_SHA:
        raise SystemExit("comparators/base/SHA256SUMS is not the 2026-12-09 finalize's")
    need(croot / "selection.json", CMP_SELECTION_SHA, "comparator selection")
    weights["conformal"] = need(RUNS / CONFORMAL_REL, CONFORMAL_SHA, "conformal offsets")
    weights["scene_flags"] = FLAGS_SHA
    bundle = TS.S.load_pickle(croot / "bundle.pkl")
    desc = sorted({n for t in bundle["claim_targets"] for n in bundle.get("descriptive", {}).get(t, {})})
    # ---- data
    man = paths.MANIFESTS / f"orbit_{DATA_VERSION}.json"
    man_sha = need(man, MANIFEST_SHA, "data manifest")
    pins = LK.make_data_pins()
    shared = {k: (pins[k]["content_sha256"] == v["content_sha256"]) for k, v in v1f["data_pins"].items() if k in pins}
    if not all(shared.values()):
        raise SystemExit(f"data pins shared with the v1 freeze differ: {[k for k, v in shared.items() if not v]}")
    probe = runtime_third_party([croot / "bundle.pkl"],
                                [v1f["satwq_checkpoints"][0], U.network_dir(RUNS / ARM_ROOT_REL, ARM, 0, 0) / "model.pt"])
    v1_mods = {m for d in v1f["environment"]["distributions"].values() for m in d.get("modules", [])}
    environment = {**G1.environment_pin(sorted(set(probe) | set(G1.ENV_FLOOR) | v1_mods)),
                   "rule": "re-review F-6 (v1 rule), freeze review 2026-12-14 F-1: version and RECORD sha256 of every "
                           "distribution with a module in the M2S look's runtime import set (fresh interpreter: "
                           "orbitv2_test_s.py, orbit_v2.testrows, the comparator bundle, one v1 and one v2 network) "
                           "or guard.ENV_FLOOR, plus every module of the v1 freeze's pin (a superset: prediction may load "
                           "more than imports do); verified by the look before the claim (guard.verify_environment)",
                   "probe_modules": probe}
    cand = {
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "look": LK.LOOKS[0], "status": "CANDIDATE",
        "split_sha256": SP.split_sha256(),
        "weights_sha256": weights,
        "ssl_pretrain_sha256": ssl_sha,
        "comparators": {"root": CMP_ROOT_REL, "sha256sums": CMP_SUMS_SHA, "selection_sha256": CMP_SELECTION_SHA,
                        "claim": list(TS.S.CLAIM), "descriptive": desc, "fit_scheme": bundle["fit_scheme"]},
        "artifacts": {"v1": {"satwq_checkpoints": list(v1f["satwq_checkpoints"]),
                             "fitted_baselines": v1f.get("fitted_baselines"), "blend_with": v1f.get("blend_with")},
                      "v2": {"arm": ARM, "root": ARM_ROOT_REL},
                      "comparators": {"root": CMP_ROOT_REL},
                      "conformal": CONFORMAL_REL, "scene_flags": str(FLAGS)},
        "sealed_models": {"v1_networks": len(v1f["satwq_checkpoints"]), "v2": True, "track_n": False,
                          "comparators": list(TS.S.CLAIM), "descriptive": desc},
        "data_version": DATA_VERSION, "data_manifest_sha256": man_sha, "data_pins": pins,
        "data_pins_shared_with_v1_freeze": shared,
        "stamped_sha256": LK.stamped_sha256(),
        "test_s_primary_cell": primary,
        "scene_rule": {"split_report": str(SPLIT_REPORT.relative_to(REPO)), "split_report_sha256": SPLIT_REPORT_SHA,
                       "decision_counts": rep["scene_rule_section_1_6"].get("decision_counts"),
                       "flags_file": str(FLAGS.relative_to(REPO)), "flags_sha256": FLAGS_SHA,
                       "label_words": CL.SCENE_WORDS[primary]},
        "binding_counts": rep["test_s_primary_counts"],
        "power_status": power_status,
        "power_record": {"dir": str(POWER_DIR), "sha256": POWER_SHA, "stamp_row": POWER_STAMP_ROW,
                         "val_rows_sha256": st["sha256"]["val_rows"]},
        "under_powered": up,
        "v1_weights_sha256": v1f["weights_sha256"], "v1_freeze_sha256": v1_sha,
        "config_sha256": {"configs/orbit_v2/a0.yaml": sha(REPO / "configs/orbit_v2/a0.yaml")},
        "m7_keys_sha256": M7.LIST_SHA256,
        "environment": environment,
        "records": RECORDS, "disclosures": DISCLOSURES, "notes": list(TS.NOTES), "time_ordering": TIME_ORDERING,
    }
    LX.under_powered(cand, expected)                     # the look's own check of the R-18b entry (R-1)
    cand["scoring_code_sha256"] = LK.scoring_code_sha256()   # last
    missing = [k for k in LK.FREEZE_KEYS if k not in LK.AUTH_KEYS and not cand.get(k)]
    if missing:
        raise SystemExit(f"candidate lacks {missing}")
    return cand


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    cand = build()
    text = json.dumps(cand, indent=1, sort_keys=True, default=str) + "\n"
    if not a.write:
        print(text)
        return 0
    fd = os.open(OUT, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    print(json.dumps({"written": str(OUT), "sha256": sha(OUT), "scoring_code_sha256": cand["scoring_code_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
