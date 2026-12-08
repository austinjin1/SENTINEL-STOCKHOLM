# M2 SENTINEL-Orbit, round 3: lead rulings 05 (2026-12-08)

**When this was decided.** Before the M2/test claim, and before any SceneRef gate quantity or Atlas validation number was computed.

**O22. SceneRef does not enter M2S/test this round.**
- §2.4 and §12 item 5 require any SceneRef validation number to have a dated addendum stamped before the M2/test claim.
- Evaluating SceneRef's gates and training it would hold the v1 looks for a gated arm whose gates are not yet known. The v1 looks go as soon as their FREEZE is pushed.
- SceneRef stays a planned arm for a later round. Nothing about it is evaluated now.

**O23. Atlas's §2.3 selection and K2 use a new scoring script.**
- The script sits outside the frozen globs, under `scripts/adhoc/orbit/`, and has tests.
- The independent reviewer checks it BEFORE it reads any validation number.
- Its sha256 is registered before it runs.
