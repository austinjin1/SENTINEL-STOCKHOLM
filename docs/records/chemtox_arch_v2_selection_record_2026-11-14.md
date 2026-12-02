# M4 ChemTox arch-v2 — pool-validation selection record (CPU queue, started 2026-11-14 03:04 EST)

A results record for the selection round, kept beside the registry rows of experiment
`chemtox_arch_v2_select`. Not a protocol file: nothing here changes a rule. Governing text in
precedence order: `chemtox_arch_v2_lead_rulings.md` (`553be413…`), the guard rulings, addendum 01
rev 1, the stamped amendment. **All three test blocks are descriptive only (F1); nothing in this
record is or can become a §15.1 label.**

## Facts to carry into every results table of this round

1. **On T1, `trivial_per_chemical_mean` equals `trivial_global_mean` on every fold, by
   construction.** The T1 selection folds hold out whole chemical hold-out units (amendment §7.1),
   so every validation chemical is unseen and the per-chemical baseline falls to its declared §4.5
   fallback, the training mean. Two identical columns in a T1 table are therefore expected, not a
   bug. **It differs on T6**, where chemistry is seen and only duration is held out. Observed on
   all four T1 folds in the first cells of the queue (registry rows `b80000cf9e0a`, `b151d872304c`,
   `a3425b785ba2` and the G3 row, equal to the global-mean rows to four decimals).
2. **The T6b combined fold `G2xTOP` is scored as its own cell and never enters the T6 mean**
   (lead ruling 2026-11-14; the protocol was silent and the lead ruled before any number existed).
3. **The queue's "actual/central" tracking ratio over-reads early.** The central estimate counts a
   fixed baseline as 0 s and every configuration of an entry at its *default* configuration's cost;
   the actual includes the one-off pool load, ~2–4 s of predict/registry/parquet overhead per cell,
   and the grid's heavier configurations (R1 config 1 fits in 78.7 s where config 0 fits in 25 s).
   The watchdog's WARN at 17 cells (`x1.4`, 2026-11-14T08:08:38Z) is this artefact, not the grid
   running slower than budgeted: the R1 default fits ran at 22.2–25.9 s against a 33.9 s central.
   The figure that bounds the run is **actual/upper**, against the measured most-expensive
   configurations; the lead asked for readings at 100 and 139 cells before any conclusion.

## Tracking checkpoints (filled as they arrive)

| cells | actual h | central h of work done | upper h of work done | actual/central | actual/upper | note |
|---|---|---|---|---|---|---|
| 16 | 0.044 | 0.038 | 0.228 | 1.17 | 0.19 | first heartbeat |
| 18 | 0.089 | 0.057 | — | 1.58 | 0.26 | R1 config 1 (78.7 s fits) entering |
