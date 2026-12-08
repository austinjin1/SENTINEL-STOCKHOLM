# M2 SENTINEL-Orbit, round 3: lead rulings 06, Atlas K2 (2026-12-08)

**When this was decided.** Before any Atlas or comparator validation number on the Landsat cell, and before the K2 scoring script reads a value.

**O24 (Q1). Member selection for the Landsat claim.**
- For K2 and Test-L, each comparator family's member is selected per target on the **Landsat validation cell**: val role × L5/7/8/9 × dated ≤ 2023, the §6.5 cell.
- Selection uses the stamped rule, `orbit_v2.comparators.select_member` with `val_mdsa`.
- The S2 claims keep `valxval_lake`.
- The Landsat-only families cannot be scored on the S2 cell. Selecting on the same cell K2 judges favours the comparator.

**O25 (Q2). K2's comparators are those the stamped text names:** every §3.2 claim comparator (the Landsat members) and the R-10 average.
- The D3 published comparators (the RF after Hanly 2025 for chl-a, and the RF after Rubin 2021 for Secchi) are Test-L comparators (§3 item 6). They face Atlas at the look.
- Each needs its independent review and its fit BEFORE the Test-L FREEZE. K2 does not wait for them.

**O26 (Q3). K2's point estimate** is the natural row-weighted MdSA over all labelled rows of the Landsat validation cell, for both chl-a and Secchi. Each of the 3 seed units must beat each comparator on each endpoint.
- The §6.4 unit-balanced draw is defined on the locked test ids and is not reused on validation.
