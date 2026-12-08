# M2 SENTINEL-Orbit round-3 amendment: lead stamp and rulings (2026-12-07)

**Stamped together** (the lead read every file in full on 2026-12-07):

| File | sha256 |
|---|---|
| `docs/preregistration/orbit_round3_amendment.md` | `9d36c1151abed68ece13ebcc2d0b38376256acebf5f69adafa09e85f0e550bf2` |
| `docs/preregistration/orbit_round3_route.md` | `ae534f6b76d178ca16f56430f471b8b2aa0b1cf8be0629336fe73f13ffafd148` |
| `docs/novelty_checks/orbit_round3_20261207.md` | `8f143d656d500a3015ecddc0855893d92004bc6efe76f3c1f977ae74312c692a` |
| `docs/preregistration/orbit_testL_ids_20261207.txt` | `d0d6713cf8b9e9c0f3b0a5746e1166a732b0d1efde97158ad0cda39dbdc6409f` |
| `docs/preregistration/orbit_testL_lock_20261207.json` | `3942896056a86069c60071b2820fc367d228061f617c34d581e859d7c0e77487` |

**Pin check.** All 31 entries of amendment §1 and §11 were re-hashed by the lead, and all match.

**What governs.** These files are read with part 1, part 2 (E1–E9) and part 3 (`bccfe345…`) of the round-3 rulings.
Where this file differs, this file wins.

**This stamp satisfies E3 / R-22.** The round-3 amendment is stamped before any `M2/test` claim.

## Rulings attached to the stamp (§12 of the amendment)

**O1. Test-L family.** The default is adopted: {chl-a, Secchi}, Holm 2, with A3 applied per cell, using the binding
MDE recomputed once before the freeze (§6.5).
- The Secchi-only, α 0.05 alternative is **refused**. It was considered after the planning MDE existed, and adopting
  it would be choosing a design by its power.

**O2. Test-S cross-role pseudo-replicates (§5 item 4): approved.** This is a leakage guard, decided from keys only,
and registered before any score.

**O3. Build gate (§4.5): approved.**
- `dev_v6a` follows the build-gate pattern, and the R-6 scene-key exclusion of §4.4 applies.
- The lead writes the gate row once the builder's sha256 is final and the keys-only pass is registered.

**O4. D3 re-implementations: approved.** These are the RF after Hanly, Webster and Soranno 2025 (Test-L, Track N DOC)
and the RF after Rubin 2021 (Test-L Secchi). Each is used only if the authors' code cannot run on our inputs, is
reviewed independently before its first fit, and is named "re-implemented after <paper>".

**O5. SceneRef.** Its gate is confirmed. Without a dated addendum stamped before the `M2/test` claim, it cannot enter
`M2S/test`.

## Further rulings

**O6. Routes (FIC), fixed now** as in the route file:

| Cells | Route |
|---|---|
| Headline, Track U, Test-S (H1-S chl-a, H2-S Secchi, TSS), Track N DOC, Test-L, events | SOTA |
| Track N TP and TN | First-in-class |

**O7. Order of work.**

| Item | When |
|---|---|
| **v1 headline look** | After the independent re-review of candidate `23d9d5c4…` returns PASS, and any fixes are re-reviewed. Then the FREEZE: commit and push (part 2 C1), the lead's `FREEZE_orbit.json`, then the claim. |
| **A0 / A1 base block (§2.1)** | Filled only after that re-review passes |
| **Atlas** | After the `dev_v6a` gate row (O3) |
| **Development fits** | Under part 3 P3-1: a pre-review code-pin entry is registered first, and the code review runs in parallel |

**O8. Shared code.** The 25 shared files of the v1 look closure stay 0444 until `M2/test` and `M2U/test` are sealed
(`docs/plans/round3/SHARED_CODE_FREEZE_M2.md`).

**O9. `wqp_v2`.** `sentinel/data/wqp_v2.py` (`a1a665e8…`) is being reviewed with the v1 candidate. New tracks may use
it only after that review passes. Until then it is pinned here as drafted.
