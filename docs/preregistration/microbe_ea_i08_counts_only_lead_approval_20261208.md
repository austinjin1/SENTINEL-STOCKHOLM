# M3 SENTINEL-Microbe, England: the lead's written approval of the I-08 count-only run (2026-12-08)

**What is approved.** ONE run of `scripts/data/microbe_ea_counts_only.py`, under these conditions:
- **The script.** Its sha256 must be `feecbc87184e30c9044b0b0d8bffa21fe0fb9150514a510cc2eee4d8fd257183`, with `sentinel/models/microbe_ea/counts.py` at `72e0e7f4139634af83f07d8df9a64a012c89c45bf08d6a60cad594e8baa546b0`. Both are pinned in England code pin `889ac6dba6e1`, and the lead checked both against disk before writing this.
- **The basis.** The England re-check is PASS (`reviews/microbe_ea_dev06_recheck_20261208.md`), and the lead stamped the pin and the re-check together (row `8bfb23e3f7d6`). The re-check found no earlier count-only run (0 `counts_only` rows).
- **How it runs.** Once, with `python -I`, as its header requires. It writes `docs/preregistration/microbe_ea_counts.json` once, with O_EXCL and mode 0444, and registers one pre-look row `counts_only`.
- **What it may emit.** Counts only, as the script states:
  - linked-run counts;
  - per determinand and letter group, the number of labelled cells and of non-parsing cells;
  - the §4.5 decisions taken from those counts;
  - the units of each mapped column, from the Zenodo description.

  It emits no value, range, mean, quantile or censoring share.

**If the run fails.** M3 reports the failure. It does not re-run without a new written approval.
