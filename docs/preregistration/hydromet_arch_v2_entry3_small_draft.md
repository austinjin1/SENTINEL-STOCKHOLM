
---

## Entry 3 — 2026-11-12, 07:00 EST

Written by the M6 architecture-v2 engineer (AI-assisted). Status: **draft for the lead; not appended, not stamped**.
Small and immediate (lead ruling S-5): it carries the two code-pin change lines that the no-grab stacks and the
rescored table need, with both diffs, the deferral of S-2 with its bounds, and the correction of S-4. Nothing in it
depends on a stack. Everything the lead's files of 2026-11-11 assigned to "entry 2" (the CPU ruling's text, the P
figures, the second worker's figures and the withdrawal of C-2, the B-6 and B-2 test results, the ρ·c_p citation, the
B-4 class list) and the stacks, the rescored table and the former §9 go to **entry 4**, whose draft already exists
(`docs/preregistration/hydromet_arch_v2_entry3_draft.md` is renamed to entry 4 when this entry is stamped).

Entry 2 was appended by the lead byte for byte from its reviewed draft (sha256
`22f463e843edd3962504fbdd011eeff08e1bdbea71ca94cb0d1987f1eb1e8f27`) and stamped with row **`12419170b007`**
(superseding `e956ed69fd42`); this file hashed `65a1599aa604924aeb2dab5af841760983027c609f3454f24dccb9e40d02b048`
before and `ef1807ee0c735e36611a8f5e648c130f51acc8acac92dfac5554e6a68e0edef7` after the append, 0444 throughout.
Entry 2's status paragraph ("draft for the lead; not appended, not stamped") describes the draft's state at drafting
time and is superseded by the act of appending, as the stamp row records — in the same way entry 2 §2 supersedes
named text of entry 1 without editing it. Runs made under row `e956ed69fd42` and under `12419170b007` are the same
state (the deviations sha256 is not a state key; pins `84958df5…` and the code pin `574307a1…` are unchanged).

Files cited and not changed: entry-2 lead rulings `docs/preregistration/hydromet_arch_v2_entry2_lead_rulings.md`
(sha256 `1d4fe733b5be990739f6d196eb303dd6e7a432dd30e6d11a3eab90f2578aff12`, row `129fa226305d`); the batch
confirmation (sha256 `e2914a8d6a361855438c23aef932af3ec58c30741b85e99f3523bb5b6428d60a`, row `68544edc55b5`); the
code-pin record (sha256 `574307a10dd417c03997890bf4022f6ac346be01de6e2a906acbfc1e350c0182`, row `7744d6502add`, never
rewritten); `configs/hydromet_sota/v2/pins.json` (sha256 `84958df5acf2e468a8ec926a5f59d779901f50a72375188b63723c71bff1c5d9`).
The lead's rulings S-1 to S-5 of 2026-11-12 (by message; binding form in the entry-3 rulings file) are applied here.

### 1. Why: two defects in code-pinned files, found on 2026-11-12 when the last released step was first run

- **(a) 06:21:58 EST, `stack_d3`** (label form `nograb`, as gate G-D1a determined): `stack/build.py` `load_member`
  aligns a member's hour-resolved inner predictions (`inst`) to the stack's inner grab set and raises on a size
  mismatch. In the no-grab form the stack's pool is loaded without grab rows (n_grab_inner = 0), while the GBM
  no-grab members (`g1_nograb_s0–2`, `g2_nograb_s0–2`) and P carry `inst` on the 358 inner grab rows (the GBM driver
  scores J_grab in every form, reported only; P has one form). The run stopped before any fit: no artefact, no row.
  The D1 and R-TD no-grab members carry no `inst` and pass. No stack in the no-grab form had been exercised before
  the gate failed; the synthetic smoke ran the grab form.
- **(b) 06:29:24 EST, `table --rescore`**: for `d1_abl_indep_s2` the J_sonde recomputed from the saved inner
  predictions (0.11683) differs from the registered value (0.12479). `gso_mt/trainer.py` keeps `best_state` only on
  an improvement of J above `min_delta` = 1e-4 (lines 271–273) but reports `best_epoch` as the bare `argmin(J)`
  (lines 300–301). In this run epoch 8 improved J by 8e-5 over the saved epoch 2, so the weights of epoch 2 were
  saved (`.pt`, `inner_pred.npz`) while `train_info.json` and the three registry rows report epoch 8's numbers,
  which belong to weights that were never saved. No table was written.

Both were reported to the lead at once with diffs on scratch copies; no pinned file was touched before this entry.

### 2. Code-pin change 1 — `sentinel/hydromet_sota/stack/build.py` (lead ruling S-1, diff read by the lead)

Change: in `load_member`, a member's `inst` is aligned and used only when the stack has an inner grab set
(n_grab_inner > 0); in the no-grab form it is ignored, and the skip is **counted, never silent**: the audit record
that every stack writes (`combined_runs` in `stack_info.json` and `weights.json`) gains `inst_ignored` with the
number and names of the member runs whose `inst` was ignored and the stack's `n_grab_inner`. The grab-form check
(`int(z["n_grab_inner"]) != n_grab_inner` → raise) is untouched.

```diff
--- a/sentinel/hydromet_sota/stack/build.py
+++ b/sentinel/hydromet_sota/stack/build.py
@@ -53,16 +53,23 @@
     if len(done) != len(dirs):
         raise RuntimeError(f"{len(done)} of {len(dirs)} seeds are complete under {Path(dirs[0]).parent}")
     combined = VR.assert_combinable(done, release, what)
-    daily, inst = [], []
+    daily, inst, ignored = [], [], []
     for d in done:
         z = np.load(Path(d) / "inner_pred.npz")
         if int(z["n_inner"]) != n_inner or str(z["date_start"]) != date_start:
             raise RuntimeError(f"{d}: inner predictions are not on the pinned pool's inner rows")
         daily.append(z["daily"].astype("float64"))
         if "inst" in z.files:
-            if int(z["n_grab_inner"]) != n_grab_inner:
-                raise RuntimeError(f"{d}: hour-resolved inner predictions are not on the inner grab set")
-            inst.append(z["inst"].astype("float64"))
+            if n_grab_inner == 0:
+                # no-grab label form: the stack has no inner grab set to align to, so a member's reported-only
+                # hour-resolved predictions (GBM, P) are ignored and the inst endpoints take the daily weights
+                # (stack.yaml inst_weights_nograb; entry 1 §9.4). The skip is counted, never silent (lead ruling S-1).
+                ignored.append(Path(d).name)
+            else:
+                if int(z["n_grab_inner"]) != n_grab_inner:
+                    raise RuntimeError(f"{d}: hour-resolved inner predictions are not on the inner grab set")
+                inst.append(z["inst"].astype("float64"))
+    combined["inst_ignored"] = {"n_runs": len(ignored), "runs": ignored, "n_grab_inner_of_stack": int(n_grab_inner)}
     if inst and len(inst) != len(daily):
         raise RuntimeError(f"{Path(dirs[0]).parent}: some seeds lack hour-resolved inner predictions")
     return {"daily": np.mean(daily, axis=0), "inst": np.mean(inst, axis=0) if inst else None, "n_seeds": len(done),
```

Evidence on the real members (patched copy, nothing written): no-grab form, `g2_nograb_s0–2`: daily (256, 5844, 7),
inst None, audit n_runs 3; grab form (358): inst (358, 5844, 2), audit n_runs 0; wrong grab set (100): raises as
before; `d1_abl_nograb_s0–2`, no-grab form: inst None, audit n_runs 0. Tests added to
`tests/test_hydromet_sota_v2_stack.py` (unpinned) with the fix: (i) a no-grab stack ignores a member's `inst` and
records the count; (ii) a grab-form stack still raises on a mismatched non-zero grab set.

New sha256 of the file: `e2272cf03224d30362a66b20c084861639fe0589aad7d7b3ffdda32ee1f744eb`. Runs repeated because of this line: **none** (no stack
has run; `stack_d3` left no artefact and no row). Class under B-4: stack (recorded for combining fit runs; binding
among stack runs).

CODE PIN CHANGE: sentinel/hydromet_sota/stack/build.py sha256 e2272cf03224d30362a66b20c084861639fe0589aad7d7b3ffdda32ee1f744eb

### 3. Code-pin change 2 — `sentinel/hydromet_sota/gso_mt/trainer.py` (lead ruling S-3, diff read by the lead)

Change: the epoch whose weights are kept is marked in the history (`h["kept"] = True`, inside the existing
`min_delta` branch, where `best_state` is overwritten), and the reported best epoch is the **last kept epoch**
instead of the bare `argmin(J)`. The resume path restores the history, and with it the flags, from the checkpoint.
No training step, loss, datum, seed or saved weight changes.

```diff
--- a/sentinel/hydromet_sota/gso_mt/trainer.py
+++ b/sentinel/hydromet_sota/gso_mt/trainer.py
@@ -271,6 +271,7 @@
                 if jv < best - cfg.min_delta or not np.isfinite(best):
                     best, bad = jv, 0
                     best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
+                    h["kept"] = True                         # the state written to disk is this epoch's
                 else:
                     bad += 1
                     if bad >= cfg.patience:
@@ -297,8 +298,10 @@
                 log(f"[v2.{cfg.arm}] job budget {job_minutes} min used after epoch {epoch}; resume checkpoint written")
                 raise ResumeNeeded(str(resume_path))
         self.state = best_state or {k: v.detach().cpu() for k, v in net.state_dict().items()}
-        js_hist = [h.get("J") if h.get("J") is not None else np.inf for h in self.history]
-        kb = int(np.argmin(js_hist)) if js_hist and not refit else len(self.history) - 1
+        # the reported best epoch is the epoch whose weights were kept (an improvement above min_delta), never a later
+        # epoch whose J is lower by less than min_delta and whose weights were not saved
+        kept = [i for i, h in enumerate(self.history) if h.get("kept")]
+        kb = kept[-1] if kept and not refit else len(self.history) - 1
         self.info.update({"arm": cfg.arm, "n_params": n_params(net), "epochs": len(self.history), "refit_epochs": refit_epochs,
                           "best_epoch": None if refit else kb, "best_J": None if refit else self.history[kb].get("J"),
                           "best_j_sonde": None if refit else self.history[kb].get("j_sonde"),
```

**S-3 table — every finished early-stopped neural run (23), reported best epoch and numbers before and after the
change, replayed from each run's own history with min_delta = 1e-4** (refits have no best epoch and are not listed;
the refits read `best_epoch + 1` from the early-stopped run of the same point and seed):

| Run | best epoch before | after | best_J before | after | best_j_sonde before | after | best_j_grab before | after | |
|---|---|---|---|---|---|---|---|---|---|
| `d1_abl_indep_s0` | 6 | 6 | 0.16064 | 0.16064 | 0.12137 | 0.12137 | 0.31773 | 0.31773 | same |
| `d1_abl_indep_s1` | 11 | 11 | 0.15107 | 0.15107 | 0.11689 | 0.11689 | 0.28781 | 0.28781 | same |
| `d1_abl_indep_s2` | 8 | 2 | 0.16359 | 0.16367 | 0.12479 | 0.11683 | 0.31881 | 0.35105 | **changed** |
| `d1_abl_nograb_s0` | 7 | 7 | 0.11723 | 0.11723 | 0.11723 | 0.11723 | None | None | same |
| `d1_abl_nograb_s1` | 13 | 13 | 0.12076 | 0.12076 | 0.12076 | 0.12076 | None | None | same |
| `d1_abl_nograb_s2` | 5 | 5 | 0.12194 | 0.12194 | 0.12194 | 0.12194 | None | None | same |
| `d1_g1_s0` | 13 | 13 | 0.15465 | 0.15465 | 0.11717 | 0.11717 | 0.30461 | 0.30461 | same |
| `d1_g1_s1` | 8 | 8 | 0.15494 | 0.15494 | 0.11814 | 0.11814 | 0.30213 | 0.30213 | same |
| `d1_g1_s2` | 5 | 5 | 0.15050 | 0.15050 | 0.11724 | 0.11724 | 0.28353 | 0.28353 | same |
| `d1_g2_s0` | 6 | 6 | 0.15645 | 0.15645 | 0.11427 | 0.11427 | 0.32519 | 0.32519 | same |
| `d1_g3_s0` | 17 | 17 | 0.15480 | 0.15480 | 0.12043 | 0.12043 | 0.29230 | 0.29230 | same |
| `rtd_fixed_s0` | 34 | 34 | 0.15568 | 0.15568 | 0.12204 | 0.12204 | 0.29022 | 0.29022 | same |
| `rtd_fixed_s1` | 27 | 27 | 0.15459 | 0.15459 | 0.11974 | 0.11974 | 0.29397 | 0.29397 | same |
| `rtd_fixed_s2` | 22 | 22 | 0.15807 | 0.15807 | 0.12076 | 0.12076 | 0.30735 | 0.30735 | same |
| `rtd_published_s0` | 25 | 25 | 0.11952 | 0.11952 | 0.11952 | 0.11952 | None | None | same |
| `rtd_published_s1` | 9 | 9 | 0.12853 | 0.12853 | 0.12853 | 0.12853 | None | None | same |
| `rtd_published_s2` | 6 | 6 | 0.12672 | 0.12672 | 0.12672 | 0.12672 | None | None | same |
| `rtd_w_fixed_s0` | 17 | 17 | 0.15592 | 0.15592 | 0.12447 | 0.12447 | 0.28171 | 0.28171 | same |
| `rtd_w_fixed_s1` | 8 | 8 | 0.15344 | 0.15344 | 0.12152 | 0.12152 | 0.28111 | 0.28111 | same |
| `rtd_w_fixed_s2` | 8 | 8 | 0.15163 | 0.15163 | 0.12475 | 0.12475 | 0.25917 | 0.25917 | same |
| `rtd_w_published_s0` | 0 | 0 | 0.12383 | 0.12383 | 0.12383 | 0.12383 | None | None | same |
| `rtd_w_published_s1` | 3 | 3 | 0.12342 | 0.12342 | 0.12342 | 0.12342 | None | None | same |
| `rtd_w_published_s2` | 4 | 4 | 0.12031 | 0.12031 | 0.12031 | 0.12031 | None | None | same |

22 of 23 runs report the same epoch and the same three numbers after the change; the refit epochs of every refitted
run (`d1_abl_nograb_s0–2`) are unchanged. The one changed run, `d1_abl_indep_s2`, was never refitted (the g1 and
abl_indep refits are not run — lead's answer 5 of 2026-11-12). Nothing is retroactive.

Tests added to `tests/test_hydromet_sota_v2_gso.py` (unpinned) with the fix: (iii) a run whose later epoch improves J
by less than min_delta reports the kept epoch and its numbers, and its saved state equals that epoch's; (iv) a run
resumed across processes (the live path: `g2_nograb_s0`, `g2_nograb_s1`, `g2_nograb_s2` each resumed once) reports
the kept epoch. **Demonstrated on 2026-11-12 06:59 EST** against the patched and the pinned modules (scratch file
`scratchpad/m6v2/test_fix_demo.py`, 7 passed): with a scripted J sequence 0.30, 0.20, 0.19995, 0.21 (epoch 2 improves
by 5e-5 < min_delta; patience 2), the pinned trainer reports best epoch 2 and the patched trainer epoch 1; in both the
saved state is bit-identical to a run of the same seed stopped after epoch 1; resumed after every epoch
(`job_minutes` 1e-9, 4 processes), the patched trainer reports epoch 1 with history flags kept = [T, T, F, F] and the
pinned one epoch 2. The stack tests (i) and (ii) likewise: pinned raises in the no-grab form, patched returns daily
only with `inst_ignored` n_runs 3; both raise on a mismatched grab set of 100 and both accept 358.

New sha256 of the file: `08fbcb6538d268fcba3eea04822b14808ee042142c9a9a809fa1035d79843e0d`. Runs repeated: **none**. Class under B-4: fit-code.
Lead ruling S-3: runs made under this line **stay combinable** with the earlier ones, because the change alters no
training step, loss, data, seed or saved weight and the saved state is bit-identical — a ruling about this diff
only, not a precedent for the next fit-code line.

CODE PIN CHANGE: sentinel/hydromet_sota/gso_mt/trainer.py sha256 08fbcb6538d268fcba3eea04822b14808ee042142c9a9a809fa1035d79843e0d

### 4. The B-4 comparison is deferred (lead ruling S-2), bounded, premise machine-checked

- `build.py` is not a state key of a run record, and **no stack has run**: there are zero earlier stack runs that a
  missing `code_changed_under_stamp` comparison could let a later stack be wrongly combined with. The lead defers a
  protection whose risk does not yet exist, not one whose risk is live; the distinction is recorded here in those
  terms. E-2 stands: `gso_mt/runner.py` is not touched for this.
- Bounds (S-2 as corrected by the lead on 2026-11-12): (a) the comparison is implemented with the first code-pin
  line **whose diff changes a fit** — any line that alters a training step, a loss, data, a seed, a saved weight or
  a row set — or with the first `runner.py` entry, whichever comes first. Neither line of this entry is such a line:
  the `build.py` line is stack class and not a state key, and the trainer line is reporting-only with the saved
  state bit-identical (S-3); so neither triggers the bound, the stacks may run, and `runner.py` stays untouched.
  (b) a test (`tests/test_hydromet_sota_v2_guard.py`, unpinned) asserts that the `code_changed_under_stamp` map of
  every non-smoke run record under `sota_v2/` is `{}` except for the two labels of this entry at their new hashes,
  so the premise of the deferral fails loudly the moment it stops being true.

### 5. Correction of three registered numbers (lead ruling S-4)

The three `M6V2/inner_v1` rows of `d1.abl_indep_s2` — `e53f6337eccf` (J 0.16359), `ddfba2a8fa81` (J_sonde 0.12479),
`c1f219b579e1` (J_grab 0.31881), 2026-11-11T23:27:01Z — report epoch 8, whose weights were never saved; they are
wrong, not stale, and are **superseded** by the saved state's numbers: epoch 2, J 0.16367, J_sonde 0.11683,
J_grab 0.35105. Four rows record this (lead's answer on S-4, 2026-11-12 07:00 EST): the narrative row
`1ddb0d51985f` (`M6V2/decisions_v1`, model `d1.abl_indep_s2`, metric `correction_saved_state_J_sonde`, 06:56 EST)
names the three superseded ids and explains the mechanism in prose; and three field-based rows written 07:02 EST
under `M6V2/inner_v1`, model `d1.abl_indep_s2`, each with the registry's own `supersedes` field — `86f5342a6c8c`
(J 0.16367, supersedes `e53f6337eccf`), `e6cd443c8d83` (J_sonde 0.11683, supersedes `ddfba2a8fa81`),
`e781d74d0ed2` (J_grab 0.35105, supersedes `c1f219b579e1`) — so that the registry's default view
(`registry_frame`, which drops superseded rows) serves the saved-state numbers, while the append-only file keeps
the wrong rows visible for anyone auditing the sequence. Verified after writing: the default frame lists exactly
the three new rows for `d1.abl_indep_s2`. Run artefacts untouched. The affected run
is ablation (b) seed 2, reported only; the gate G-D1a, the selection, every reference and every stack member were
checked by replaying the gating on every history (§3 table) and agree between saved state and reported epoch.

### 6. After this entry is stamped (order ruled in S-5)

1. The two fixes are applied to the two files so that they hash to the shas above; the four tests of §2–§3 and the
   premise test of §4 are added; the full test set runs; `verify_code_pins` reports both files under
   `code_changed_under_stamp`.
2. The three stacks (`d3`, `ref_stack`, `ref_stack_w`, label form nograb) and `table --rescore` run on one CPU worker;
   then the grab-form GBM seeds `g2_sel_s2`, `g2_sel_s1`, `g1_sel_s1`, one at a time. No second CPU worker without a
   new written ruling.
3. Entry 4 carries the stacks, the table and the obligations listed at the top.
