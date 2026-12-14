"""Register the D23-14 count after the TF25 look (lead ruling of 2026-12-08).

D23-14 (accepted): censored window results that carried a value have the value cleared to NaN before the frozen label
chain. The ruling: "its count goes in the look report, registered post-look from the anchored label_report.json".

This script runs once, after SCORED.json exists. It reads only the anchored `scores/label_report.json`, after checking
its sha256 against SCORED.json and against every `tf25_test_scores` row. It writes one registry row. It writes nothing in
the look namespace (its run record goes to `sentinel_runs/lite/tf25_look_post`).

    nice -n 10 python -B scripts/eval/lite_tf25_d23_14_count.py
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.lite import runner as R  # noqa: E402
from sentinel.models.litev2 import tf25_look as TL  # noqa: E402

EXP = "lite_r3dec/tf25_look_d23_14_count"
KEY = "censored_window_results_value_cleared"


def main() -> int:
    fr = TL.load_frozen()
    look = paths.RUNS_ROOT / "lite" / "tf25_look"          # not run_dir(): nothing is created in the look namespace
    scored = look / "SCORED.json"
    if not scored.is_file():
        raise SystemExit("SCORED.json does not exist: the D23-14 count is registered after the look only")
    if TL.registry_entries(EXP):
        raise SystemExit(f"{EXP} is already registered (this script runs once)")
    sc = json.loads(scored.read_text())
    if sc.get("freeze_sha256") != fr["_sha256"]:
        raise SystemExit("SCORED.json names another FREEZE")
    f = look / "scores" / "label_report.json"
    want = sc["artefacts_sha256"]["label_report.json"]
    got = TL.sha_file(f)
    if got != want:
        raise SystemExit(f"label_report.json differs from its anchor in SCORED.json ({got} != {want})")
    rows = [r for r in TL.registry_entries() if r.get("experiment") == TL.SCORE_EXP]
    anchors = {((r.get("extra") or {}).get("artefacts_sha256") or {}).get("label_report.json") for r in rows}
    if not rows or anchors != {want}:
        raise SystemExit(f"the {TL.SCORE_EXP} rows do not all anchor this label report: {sorted(map(str, anchors))}")
    by = {k: int(v) for k, v in json.loads(f.read_text())[KEY].items()}
    total = sum(by.values())
    with R.training_run(EXP, {"freeze_sha256": fr["_sha256"], "label_report_sha256": want},
                        paths.run_dir("lite", "tf25_look_post")) as run:
        row = log_result(workstream=TL.WS, experiment=EXP, model="tf25_labels", metric=KEY, value=float(total),
                         split="TF25 look: label step after the seal (all strata)", artifacts=[str(f)],
                         notes="D23-14 (accepted 2026-12-08): censored window results whose value was cleared to NaN "
                               "before the frozen label chain; count read from the anchored label_report.json",
                         extra={"by_label": by, "label_report_sha256": want, "scored_json_sha256": TL.sha_file(scored),
                                "freeze_sha256": fr["_sha256"], "code_pin": fr["code_pin"], "deviation": "D23-14",
                                "descriptive": True})
        run.metric(KEY, float(total))
        print(json.dumps({"row": row["id"], KEY: total, "by_label": by}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
