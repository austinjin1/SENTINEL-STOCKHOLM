# Erratum to the no-TabPFN binding ruling for M4 (stamp row `44f926b07868`), 2026-12-15

**The ruling's §2 enumerates two TabPFN registration sites. There are six, and the one that matters most is in
neither the lead's list nor the workstream's.** The fault is the lead's: §2 named `spaces.py:84` and `cycle.py:183`
and then asserted a guard requirement against that list, which is the same partial-population error this project has
corrected five times today — and it was made in the act of writing a rule about exhaustiveness.

## The complete enumeration, `grep -n tabpfn` over both modules

| # | Site | What it does |
|---|---|---|
| 1 | `spaces.py:84` | `SPACES = {…, "tabpfn": TABPFN_SPACE, …}` — search-space registry |
| 2 | `cycle.py:183` | `"chemeleon_tabpfn": CHEMELEON_TABPFN_SPACE` — second space registry |
| 3 | `cycle.py:186` | `MODEL_ALIAS = {…, "chemeleon_tabpfn": "tabpfn"}` — alias resolution |
| 4 | `cycle.py:233` | `SCREEN_CAPS["chemeleon_tabpfn"] = {"max_train_rows": 3000, "n_estimators": 2}` — screening caps |
| 5 | `cycle.py:247` | `if fam in ("tabpfn", "embeddings") and "device" not in out:` — device injection |
| 6 | **`cycle.py:293-296`** | **`if model == "tabpfn": from .tabpfn_model import make_tabpfn … return make_tabpfn(seed)`** — **the constructor dispatch** |

**Site 6 is the operative one and nobody listed it.** Sites 1–5 are tables; site 6 is the branch that actually
imports the wrapper and returns a fitted-model factory. A prohibition enforced against the tables and not against the
dispatch is a prohibition against the index of the thing rather than the thing.

## Corrections

1. **"Two registration sites" is withdrawn; the count is six**, enumerated above by line.
2. **The workstream's correction was also incomplete.** It reported three — `SPACES`, `MODEL_ALIAS` and
   `SCREEN_CAPS['chemeleon_tabpfn']` — having found the third with a scanner that fired on the real registries, which
   is how it should be done. But its scanner looked for *registry membership*, so it could not see a dispatch branch
   that is an `if` on a string. **Two independent partial enumerations agreeing on neither total is itself the
   signal**: when the lead says two and the author says three, the answer is usually neither.
3. **The guard requirement is restated against the complete list.** The test required by §2 asserts, in addition to
   what it already does: that no module M4 loads reaches **any** of sites 1–6, naming the dispatch explicitly, and
   that `make_tabpfn` has no reachable caller in M4's import closure. The workstream's existing test already covers
   the dispatch in substance — its clean-subprocess check imports exactly what the round-3 runner imports and
   observes 1,475 modules with zero matching `tabpfn`, which would fail if site 6 were reachable — but **the test
   must assert the property by name, not pass by luck of what the runner happens to import.**
4. **Everything else in the ruling stands**: the prohibition, the override of part 2 §C2, the disposition of the 73
   historical rows (49 on `/test`), the finding that round 3 is clean and the fits cannot reach TabPFN, and the
   instruction not to delete the module or edit the registries while fits run under pin 07.

## Lesson

The lead wrote "a registered name is a reachable route, and the route is closed by a guard, not by the absence of a
caller" — and then enumerated the routes by eye instead of by `grep`, missing the only one that constructs the
model. **Enumerate with the tool, then count; do not count from the examples that came to mind.** The workstream's
scanner was the right instrument and found one the lead missed; it needed widening from "is it registered" to "is it
reachable", which is the same distinction between a name appearing and a call being made that this project has now
recorded six times in one day.
