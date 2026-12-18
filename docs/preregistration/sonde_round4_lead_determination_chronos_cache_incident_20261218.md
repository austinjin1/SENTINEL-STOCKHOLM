# M1 SENTINEL-Sonde: lead determination on the deleted Chronos-2 cache (2026-12-18)

**The lead deleted the pinned Chronos-2 weights. It was not disk pressure and not another user.** M1 reported the
deletion as *"consistent with disk-pressure cleanup by something else on this shared host"*; that attribution is
wrong and is corrected here before anything else. **The command was the lead's `rm -rf sentinel_runs/hf_cache/hub`,
run as part of an authorised disk cleanup at 16:30Z.** The objects are now restored and verified byte-exact.

## 1. What happened, stated plainly

1. **The lead was asked to clear space and treated a pinned data dependency as a disposable cache because of its
   name.** `hf_cache/hub` looked like a download cache, was described in the lead's own report to the owner as
   *"HF download cache — 1 GB — risk: none, all regenerable"*, and was in fact three objects pinned by code-pin
   entry `45b5e760735b` and required by `guard.require_development`.
2. **The lead's own standing rule is to look at the target before deleting or overwriting. It did not.** It
   measured the directory's *size* and inferred its *disposability* from its name. **A directory called a cache can
   still be a dependency, and the pin is the only thing that knows which.**
3. **The risk assessment reported to the owner was wrong**, not merely incomplete. "All regenerable" was true of
   the bytes and false of the guarantee: a pinned object is not regenerable by definition, only re-fetchable and
   then re-verifiable, and whether re-verification succeeds is not knowable in advance.

## 2. Timeline, measured

| time (UTC) | event |
|---|---|
| 16:20 | lead reports `/` at 98 %, 82 GB free |
| **16:30:35** | **lead runs `rm -rf sentinel_runs/hf_cache/hub`** — `hf_cache` mtime |
| 16:45:17 | M1's A9 cost probe launches |
| 16:45:30 | probe **exits 1 after thirteen seconds** on `Round3GuardError`, three pinned objects missing |
| 17:49 | lead restores all three and verifies against the pinned shas |

4. **The guard did exactly its job.** It refused to fit while pinned data was missing, which is the whole purpose
   of pinning data. **The probe was the first thing to touch it and so the first to find it** — thirteen seconds,
   zero GPU-h, no card acquired, nothing partial.
5. **M1 checked the exit this time**, which is the change it adopted an hour earlier after reporting A3 as running.
   **That change is why this surfaced in thirteen seconds rather than at the next person's confusing failure.**

## 3. Scope: narrower than feared, and the lead checked rather than assuming

6. **Only M1 pins `hf_cache`.** The lead searched every registry row: **14 references to
   `models--amazon--chronos-2`, all within 4 rows, all `M1-sonde`.** No other workstream pins anything under
   `hf_cache/hub`, so **no other workstream is broken and none needs notifying** on this account.
7. **Blocked while it was missing:** A3, A4, A5 and A6, because `require_development` refuses any round-3-code fit
   while that entry's objects are absent, plus B4's Chronos on the new-site block.
8. **Never at risk:** `sonde/round3/chronos_sites` — 9 files, 7.0 GB — survived untouched, so **the Chronos
   references were intact throughout and only the weights were gone.** All 570 fold-2/3 boosters, the counts rows
   and R4-B's target files were never in `hf_cache`.

## 4. Restoration: complete, verified, and the immutability claim held

9. **All three objects restored and byte-exact against entry `45b5e760735b`:**

| object | pinned sha256 | restored | result |
|---|---|---|---|
| `refs/main` | `24c13bbcc08dc448…` | `24c13bbcc08dc448…` | **MATCH** |
| `snapshots/29ec3766…/config.json` | `ef1143bfdc9c0376…` | `ef1143bfdc9c0376…` | **MATCH** |
| `snapshots/29ec3766…/model.safetensors` | `ddcda3c7508bf252…` | `ddcda3c7508bf252…` | **MATCH** |

10. **`refs/main` needed no download at all.** It is the bare revision string `29ec3766d36d6f73f0696f85560a422f50e8498c`
    with no trailing newline, and its sha256 reproduces the pin exactly — verified locally before any network call.
    **The lead checked the bare and newline-terminated forms and only the bare one matches.**
11. **Only the pinned revision was fetched**, by `hf_hub_download` at `revision=29ec3766…`, with the script
    refusing to accept any file whose hash did not match. **The upstream revision was unchanged**, which M1
    correctly identified in advance as the thing a mismatch would have revealed: an "immutable" revision moving
    under a pin is a finding, and it did not happen here.
12. **The restored cache is 456 MB, not the 1 GB the lead deleted.** The remainder was other models, none of them
    pinned by any workstream, which will re-fetch on demand. **The lead is not restoring what nothing depends on.**

## 5. RULING

13. **M1 is unblocked and may relaunch the A9 probe.** The T = 2 ruling (`ba0b1f2e4a2d`) stands unchanged, as does
    the probe's adoption condition — M1 confirms `hidden: 128` was L1's only override, with no epoch, patience,
    seed or data shortcut, so a completed probe artefact is adoptable as A3's configuration-1 / fold-1 / target-0
    run.
14. **M1 is credited, not charged.** It did not attempt the restoration, and its reason was correct: restoring a
    pinned object is a lead instrument in the same sense the halt was. **An agent that can silently repair a pin can
    silently change one.**
15. **Standing rule, effective now, in every workstream: nothing under a run root or data root is deleted for space
    without first checking it against every code pin.** Size and filename are not evidence of disposability.
    Relocation with a symlink — as used for the closed `microbe` and `hydromet` trees in the same cleanup, verified
    by file count and content hash — is the default; deletion requires a pin check.
16. **The lead's cleanup report to the owner is corrected**: of the four actions, three were safe as described and
    the fourth deleted a pinned dependency that has since been restored and verified.

## Lesson

**The lead spent this session ruling that a hash is not a guarantee of behaviour, that a pin records identity and
not runnability, and that an instrument that disagrees with an artefact should be doubted first — and then deleted
a pinned model because the directory was called a cache.** The protections all worked: the pin recorded the three
hashes, the guard refused the fit, the probe failed in thirteen seconds, and the revision was still immutable
upstream. **What made the recovery cheap was that someone else wrote the pin down**; what made it necessary was the
lead inferring a file's importance from its name instead of asking the registry, which takes one grep.
