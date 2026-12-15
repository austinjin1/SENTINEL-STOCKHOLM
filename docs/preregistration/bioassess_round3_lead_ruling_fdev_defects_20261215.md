# M5 SENTINEL-Biota, round 3: lead ruling on four defects found at the GPU boundary (2026-12-15)

Found by M5 inside the fresh window and referred up without being fixed, correctly, because each sits in a pinned or
stamped file with lanes live. The lead verified **all four independently**, from the files, before ruling.

## 0. First, a correction to the lead's own ruling

Item 6 of `bioassess_round3_lead_ruling_a24_recheck2_20261215.md` (row `c45f2cdefd78`) calls `a24_stage/cpu` "shell
debris" and requires that it be "deleted before registration". **Both halves are wrong.**

It is written by a **stamped test**: `tests/test_bioassess_r3_a22.py` (`b11d42fefdd9…`, mode 0444), line 292:

```python
monkeypatch.setattr(R, "_fit_unit", lambda *a, **k: Path(a[11]).write_text("ck") and 0 or 0)
```

`_fit_unit`'s parameters are `(a, run, D, cfg, name, g, guard_track, guard_g, primary, cols, ck, device, sha, seed,
deadline)`, so `a[10]` is `ck` and `a[11]` is `device`, whose value is the string `"cpu"`. The stub writes
`Path("cpu")` in the cwd — **off by one**. The lead confirmed the stub, the mode, the parameter order and the
recreation: M5 deleted the file as instructed and the next suite run recreated it at 08:07:50, and the lead observed
it back on disk. The same artefact exists three trees deep (`a22_stage` 04:20:36, `a23_stage` 04:49:26, `a24_stage`
07:50:19).

**Deletion alone cannot close it.** The lead's instruction was unachievable as written, and M5 was right to delete as
told, observe the recreation, and report the cause rather than delete again. The deletion requirement is withdrawn
and replaced by item 4 below.

## Ruling

1. **D-ARITY (verified; pinned file; not fixed now).** `scripts/eval/bioassess_f_fdev.py` (`ece1f538…`) line 699, the
   `--time-only` branch, passes **14 positional arguments to a 15-parameter function**. The lead's own `ast` pass over
   the file confirms it: line 686 passes 15, line 699 passes 14, and it is the only mismatched call. `deadline` lands
   in the `seed` slot and `deadline` is absent, so the call raises `TypeError`.
   - **Why it has not bitten:** line 692–694 `continue`s on `timing {name}: already logged`, and every current
     configuration was timed before a22 added `seed`. a22 updated the fit call site at 686 and **not** the timing call
     site at 699.
   - **It would crash on the first newly timed configuration.** It fails loudly and corrupts nothing.
   - **Fixed in a dedicated window, not this one**, with the lanes stopped or between segments, under its own entry,
     its own test that calls the `--time-only` branch, an independent review and a re-pin. **No new `--time-only`
     configuration is run until it is fixed.**
2. **D-TABLE-SEED is the dangerous one and it BLOCKS the replicate manifests stage.**
   `bioassess_f_fdev.py` lines 1194–1197: `stage_table` hardcodes `config={"track": a.track, "seed": 0}` and
   `notes="Round 3, French development, seed 0. PRE-REVIEW (P3-1)."`, while `--seed` is a **global** argument. So
   `table --seed 1` would log seed-1 replicates **as seed 0**. Nothing has yet; the lead confirmed 0 such rows.
   - This would silently contaminate exactly the provenance that ruling `8d14a3f87acc` and addendum_22 exist to
     protect, and it would do so **in the next stage M5 is due to run**.
   - **The replicate manifests stage does not start until this is fixed**, in the same dedicated window as D-ARITY,
     with a test that asserts a staged row's `config.seed` equals `--seed` and that the note carries no literal
     seed. This is a hard gate, not a preference.
3. **D-PLANREF (disclosure, not retroactively fixable).** `PLAN` at line 70 ends "(French development design, seed
   0)" and is passed as `plan_ref` by every `TrainingRun`. The lead counted the rows itself: **86** rows in
   `logs/training_runs.jsonl` carry `config.seed` of 1 or 2 with a `plan_ref` reading "seed 0" (M5 reported 84; the
   lead's measured figure is 86 and supersedes it).
   - The rows' own `config.seed`, `config.codepin_sha256` and `config.pre_review` are correct. `plan_ref` is a
     pointer to the governing plan, not the row's seed, and the row states its seed correctly in the field that
     means it.
   - **The written rows are not rewritten.** They are disclosed: the freeze candidate and any report state that
     `plan_ref` carries the literal "seed 0" for every replicate row, that this is an artefact of a constant string
     and not a claim about the row, and that `config.seed` governs.
   - The string is corrected in the same dedicated window, for rows written after it.
4. **D-CKSTUB (stamped test; not edited now).** The a22 stub's `a[11]` is corrected to `a[10]` in the dedicated
   window, under its own entry and review, since the file is stamped at 0444. **No assertion is invalidated:** the
   test asserts `seen["config"]["seed"] == seed` and the write is incidental. But the stub *reads* as writing the
   checkpoint and does not, which is the a22 lesson — "a test that executes a line is not a test that checks it" —
   surviving inside the very test that taught it. Until it is fixed, `cpu` reappears after every suite run and **is
   not treated as an anomaly**; the registrar and the reviewer ignore it by name.

## 5. The install window is NOT open

5. All four GPU seed lanes are complete — `s1_ma_zs` 05:22:14, `s2_ma_zs` 05:28:01, `s2_ma_full` 07:55:09,
   `s1_ma_full` 08:01:18, each `exit 0` with its `done` line, and `nvidia-smi --query-compute-apps` returns no rows.
   The lead confirmed the empty GPU table. The stale `gpu3/4/8/9.lock` text blocks nothing: `sentinel/core/gpu.py:76`
   uses `fcntl.flock(..., LOCK_EX | LOCK_NB)`, which the kernel releases on exit. M5 was right not to touch them.
6. **But the CPU `refs` lanes are live, and `bioassess_f_fdev.py` line 1550 loads `bioassess_f_final.py` at runtime**
   via `importlib.util.spec_from_file_location`. The lead verified both the live `fdev.py refs` processes and that
   load site. A live lane can therefore read `bioassess_f_final.py` while it runs, so **replacing that file now is
   exactly the prohibited act**, GPU idleness notwithstanding. This is the a21 defect's own neighbourhood, where
   that same runtime load failed for want of a `sys.modules` registration.
7. **The install window opens when no lane that can load `bioassess_f_final.py` is live** — that is, when the CPU
   `refs` lanes are between segments or done, not merely when the GPUs are idle. M5 reports 65 of 408 passes at
   `exit 0`. The lead will not install against a live loader on the argument that the subcommand probably does not
   reach line 1550; "probably does not reach" is not a basis for replacing a file under a live process.

## 6. What M5 did right, recorded

8. Four defects found, none fixed, all referred with file, line, sha, mechanism and the reason each has not yet
   bitten. It contradicted the lead's own attribution of the `cpu` file with evidence rather than accepting it, after
   complying with the instruction and observing the result. It distinguished a loud failure (D-ARITY) from a silent
   one (D-TABLE-SEED) and said which blocks what. It verified that the 08:01:13 appends to
   `logs/training_runs.jsonl` and `TRAINING_LOG.md` came from the live lane through `TrainingRun` and not from
   itself. That is the standard.
