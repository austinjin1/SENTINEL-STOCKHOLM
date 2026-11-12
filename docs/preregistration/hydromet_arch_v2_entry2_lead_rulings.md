# SENTINEL-Hydro (M6) — lead rulings on deviations entry 2

**Written by the lead:** Thu 12 Nov 2026 1:07 AM EST.

**Status.** Read-only (0444). These rulings govern the append of entry 2 to
`docs/preregistration/hydromet_arch_v2_deviations.md` and the new stamp row written in the same step. The append
itself has not happened when this file is written; §7 says what must be true first. One of these rulings
**corrects** an instruction the lead gave on 2026-11-11 (see E-2).

## 0. Files read, with their sha256 at writing

| File | sha256 |
|---|---|
| `docs/preregistration/hydromet_arch_v2_entry2_draft.md` | `22f463e843edd3962504fbdd011eeff08e1bdbea71ca94cb0d1987f1eb1e8f27` |
| `docs/preregistration/hydromet_arch_v2_entry1_lead_rulings.md` | `0c20e00354fa29b16c2f7798e335bf10203951a4e635b5ed02aada08f483fe9e` |
| `docs/preregistration/hydromet_arch_v2_cpu_lead_ruling_20261111.md` | `0d21f6dfe13107e7b12df428648c7c0d5e14d620c3854ff9fe2bf5a810b37051` |
| `docs/preregistration/hydromet_arch_v2_batch_confirmation_20261111.md` | `e2914a8d6a361855438c23aef932af3ec58c30741b85e99f3523bb5b6428d60a` |
| `scratchpad/review_m6v2_entry2/review.json` | `056f25de19efaffa77b7b89b43be56fbdc38be79392f7beb7f278ef92b642bd2` |

## 1. The review

An independent reviewer that wrote none of this read the draft at its frozen byte state and hashed it at the start
and the end of the review: `22f463e843edd3962504fbdd011eeff08e1bdbea71ca94cb0d1987f1eb1e8f27` both times,
unchanged. Verdict **`append_with_lead_rulings`**, no blocking finding.

What it verified rather than assumed: every sha256, path, registry row id, count, bound and constant in the draft
checks out against the repository and the registry; the single `D2 RELEASED` line is byte-identical to
`arm_release_token("d2")`; no `PIN CHANGE` or `CODE PIN CHANGE` line is live, including under a simulated append;
the 134-test claim reproduces with 0 failures and 0 skips; and the batch changed exactly the 8 code files and 3
tests the draft names. No leakage, no bar lowered.

**The 36 `M6V2/inner_v1` reference-fit rows are not void.** The reviewer's reason, which the lead adopts:
appending entry 2 changes no pinned file, no code-pinned file and no pin record, so the three state keys of every
run record are unchanged, and `assert_combinable` and `write_release` do not compare the deviations sha256. The
reviewer attached one condition to that conclusion, and E-2 below is the lead's answer to it.

## 2. Rulings

### E-1 — entry 2 is appended as drafted; the later obligations move to entry 3

The lead's CPU ruling and batch confirmation of 2026-11-11 both assign work to "entry 2": the CPU ruling's text,
the physics arm's wall-clock and CPU-second totals, the second worker's figures, the result of the B-6 tests, the
citation of both lead files by name and sha256, and the code enforcement of B-2. A draft frozen before those files
were written cannot carry any of it, and the physics chain was still running when they were written.

**Ruling.** Entry 2 is appended exactly as drafted, at sha256
`22f463e843edd3962504fbdd011eeff08e1bdbea71ca94cb0d1987f1eb1e8f27`. Every obligation those two files assign to
"entry 2" is discharged in **entry 3**, which the engineer drafts now that the physics chain has finished, and
which is reviewed independently and stamped in the same way. Until entry 3 exists, those two lead files and their
registry rows (`a15c846c1d5f` and `68544edc55b5`) are the record, as each of them says of itself.

### E-2 — B-2 is enforced by a test, not by editing `gso_mt/runner.py` (a correction of the lead's own ruling)

The batch confirmation said of the four unpinned import-closure files: "They are added to `code_pin_targets()` and
to the code-pin record when entry 2 is appended, so that the guard enforces what this file states." **That
instruction was wrong and is corrected here.** The reviewer showed what it would cost: `code_pin_targets()` lives
in `gso_mt/runner.py`, which is itself code-pinned, so editing it would require `CODE PIN CHANGE` lines for
`runner.py` and for each new label; and because `runner.py` holds `train_cfg`, `load_config` and `resolve_d2_diel`
it belongs to the fit-code class of ruling B-4, so under B-4 every run after that line would cease to be
combinable with the 36 reference fits. The lead's own B-2 would therefore have destroyed the combinability that
B-4 exists to protect.

**Ruling.** The substance of B-2 stands: the four hashes bind, and a change to any of them voids every fit made
after the change until the lead has read the diff and ruled. Only the enforcement changes. Before entry 3 the
engineer adds a **dedicated test** — test files are not code-pinned — that asserts the four B-2 hashes and fails
if any differs. The four labels are added to `code_pin_targets()` only under the first entry that must change
`gso_mt/runner.py` for an independent reason, together with the lead's reading of that diff (B-3) and the fit-code
comparison of B-4, all in one entry. **The code-pin record is never rewritten**, because its sha256 is a state key
of every run record.

### E-3 — the kill-rule record stands; one sentence of it is corrected

The draft's §1.6 explains the 183 static inputs of the kill-rule smoke by the smoke loader leaving out the lever
pool's new USGS fit sites. That causal claim is wrong. The reviewer traced the real cause: the trainer fits the
normaliser on the 50-location smoke subset, and the normaliser keeps a static column only if it has more than one
distinct value and at most 50 % missing at those fit sites, so 8 rare StreamCat columns that are constant across
the 20 fit sites were dropped.

**Ruling.** The kill-rule record (row `afc1fbaebe0d`, 183 static inputs, 61,973 parameters) is **accepted as the
measurement** for `thermox/nets.py` sha256 `5e554c31…85d5` and is not repeated: the 1,024 extra first-layer
weights of the released 191-input network add less than 0.02 % to the step's work, against a measured margin of
3.4× in time and 4× in memory. The sentence beginning "with the smoke loader call that leaves out the lever pool's
new USGS fit sites" is corrected by this ruling to read: *because the frozen normaliser is fitted on the 20 fit
sites of the smoke subset (entry 1 §2.1)*. The draft's own wording is not edited — the file is appended byte for
byte — and this ruling is the correct reading. Item 4 of the draft's §8 is closed.

### E-4 — D2 is released with a nominal ρ·c_p, under three conditions

`RHO_CP = 4.184e6 J m⁻³ K⁻¹` carries source "none" in the constants module, against the entry-1 rulings'
requirement of a source per value before a fit uses it. The draft's identifiability argument is sound and the
reviewer confirmed it from the code: ρ·c_p enters only through `k_day = exchange_scale × K × 86400 / (RHO_CP ×
depth)`, and both `exchange_scale` and `depth_ref_m` are learned, so an error in ρ·c_p re-scales those two
parameters rather than the fitted temperature.

- D2 is released with ρ·c_p as a **nominal** value, so marked.
- Before the first D2 grid run the engineer records a page citation for it in entry 3 (and for the
  equilibrium-temperature concept if a copy is read). The pinned value changes only if the source gives another
  figure, and then under the standard transcription-error rule.
- D2's learned depth and exchange scale are **never** reported as physical estimates, in any table, figure or
  write-up. They are fitted scale parameters of a model, and a reader must not be able to mistake them for a
  measured depth or a measured exchange coefficient.

### E-5 — when the D2 grid may start

After the append nothing in the code refuses a D2 point: `arm_release_token` is per arm, so the released line
admits every point of `d2.yaml` — g1 to g3, `abl_nodiel`, `abl_nomix` and the label-set variant. Only the lead's
word separates the stamp from a launch, and amendment §12 orders the D2 grid **after** the G-D1a outcome.

**Ruling.** The D2 grid starts only when both hold: the G-D1a outcome row exists under `M6V2/decisions_v1`, and
the lead has said so in writing. No D2 point, ablation or variant runs before that word. The outcome row now
exists — `29ec9b38f6f1`, written 2026-11-11T21:30:17+00:00 — and it is a **failure** of the gate, so the label set
the outcome determines is the **no-grab** set, and that is the only set the D2 grid runs on. The `D2 RELEASED`
line removes the code refusal and nothing else.

### E-6 — nothing launches during the append window

Between the append and the new stamp row every launch is refused at the guard, and entry-1 rulings §4 says no job
is launched during that step. Two CPU workers are now authorised, so two queues could try.

- Before the lead appends, the engineer pauses **both CPU workers and every GPU queue** and confirms it to the
  lead in writing, naming what it paused and by which PID.
- The lead appends entry 2 byte for byte and writes the new stamp row in one step.
- The engineer resumes the queues only after the lead reports the new row id.
- A process that started inside the window and stopped at the guard is restarted in its own run directory, with no
  row written for the refused attempt.

## 3. The three open points of the draft's §8

The lead ruled these in the batch confirmation of 2026-11-11 as B-3, B-4 and B-5, and the entry-2 reviewer reached
the same three conclusions independently, from the code, without seeing that file. B-3, B-4 and B-5 stand as
written there, with two details the reviewer added and the lead adopts:

- **B-3.** The form `CODE PIN CHANGE: <label> sha256 <sha256>` is what `runner.py` compiles and
  `stamped_code_states` reads with `fullmatch`; `<label>` must be exactly as `code_pin_targets()` names it and the
  hash exactly 64 lowercase hex. Last line per label wins, a non-parsing line releases nothing, and a file holding
  one leaves the deviations file refused until the line is well formed.
- **B-5.** `synthetic.py` stays unpinned. The reviewer adds that `record_d2_kill_rule` would today accept a
  synthetic smoke directory; that is fixed under the first entry that changes `gso_mt/runner.py`, and until then
  the kill-rule record of E-3 is the only one of its kind and was made on a real-pool run (61,973 parameters
  against 63,574 for the synthetic path, which is how the reviewer told them apart).

## 4. How this file is read

- E-2 corrects the batch confirmation's B-2 enforcement sentence. Where the two differ, **this file wins**; the
  rest of the batch confirmation stands unchanged.
- E-3 is the correct reading of the draft's §1.6 sentence; the draft is appended unedited.
- Entry 2 is appended only after the confirmation of E-6, and the stamp row is written in the same step.
- The id of the new stamp row and of this file's registry row are recorded in the campaign decisions file.
