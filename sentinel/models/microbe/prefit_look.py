# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-claim checks of the pinned NEON states: fixes R1–R6 of the independent NEON-path review of 2026-12-07
(``docs/preregistration/reviews/microbe_neon_look_path_review_20261207.md``; lead rulings of 2026-12-08). Under
deviations 01 (option 2), nothing is fitted inside the claim.

**The fit and transform half of** ``prefit.py`` **is not touched**, so no pinned state needs re-fitting. This
module only reads the states, the manifests, the code-pin rows and the development design.

| Fix | Function | What it refuses, before the claim |
|---|---|---|
| R1 | :func:`check_coverage` | a unit the FREEZE needs that is missing, by key (part, domain, model). A seed set other than (0,) or (0, 1, 2) as ``archv2.stochastic`` says. A unit whose targets, params, family or route differ from the definition. |
| R2 | :func:`check_pins` | a code-pin row (the FREEZE's, or any unit's) whose fit and transform modules (:data:`FIT_MODULES`; for the FREEZE's row and the rows of the deviations-02 units also :data:`EXTRA_FIT_MODULES`) differ from the current files. Data pins that differ from the FREEZE's ``microbe_wq`` pin, or from the current GEO development tables. |
| R3 | :func:`rehearse` | a state that does not load or predict. Its own domain's development rows predicted differently from the registered development OOF (P and G ``timeout``; per value, 1e-5 + 128 float32 ulps of the reference, B-4) or from the rehearsal recorded at closure (1e-9). Library versions that differ from those recorded at closure. |
| R4 | :func:`check_training_rows` | a unit whose training ids, recomputed from the development design by domain, route and track, differ from its ``train_ids_sha256`` or ``n_train``. |
| R5 | :func:`load_parts` | loads only the parts asked for. The P path loads P only, and the G manifest is read only inside the GEO ``try``. |
| R6 | :func:`closed_record` | a pre-fit without a ``PREFIT_CLOSED.json`` (written once, 0444), or with a manifest that is not read-only, or that differs from the closed record. |

**Conventions.**
- ``train_ids_sha256`` is order-dependent: sha256 of ``"|".join(ids)`` in development-design order
  (``prefit.fit_state``). The sorted-set hash is recorded beside it at closure (F4).
- The reserve route never adds .001 rows (protocol §10 C1; F5).

**Feature caches (NEON delta review B-5).** The featurisers of ``baselines``, ``features``, ``niche`` and ``v4mr``
cache on ``id()`` and a length. :func:`reset_feature_caches` clears them whenever this module changes design (between
families in :func:`rehearse`, and before :func:`check_before_claim` returns). It does this from outside the fit
modules, which stay untouched; the NEON exposure was found excluded, so this is defence in depth.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths

FIT_MODULES = ("sentinel/models/microbe/prefit.py", "sentinel/models/microbe/baselines.py",
               "sentinel/models/microbe/features.py", "sentinel/models/microbe/v4mr.py",
               "sentinel/models/microbe/niche.py", "sentinel/models/microbe/dna.py",
               "sentinel/models/microbe/design.py", "sentinel/models/microbe/archv2.py", "sentinel/data/microbe_geo.py",
               "sentinel/models/microbe/wa.py")
# NEON delta review B-3: the deviations-02 units are fitted and predicted by prefit_extra.py (WAPLSState, the 13
# baselines). It is checked for the FREEZE's row and for every row that an extra unit records. The main units never
# import it, and the rows they were fitted under predate it.
EXTRA_FIT_MODULES = ("sentinel/models/microbe/prefit_extra.py",)
P_PARTS = ("P:timeout", "P:reserve")
G_PARTS = ("G:timeout",)
CODE_PIN_EXPERIMENT = "microbe_round3/code_pin"
CLOSED_NAME = "PREFIT_CLOSED.json"
REHEARSAL_NAME = "prefit_rehearsal.parquet"
LIBS = ("numpy", "pandas", "scipy", "sklearn", "xgboost")
TOL_OOF = 1e-5            # R3 vs the development OOF: the absolute part of the bound
TOL_OOF_ULPS = 128        # B-4: plus 128 float32 units in the last place at the reference's magnitude
TOL_CLOSED = 1e-9
OOF_DIRS = {"P": ("cv/lodo", "cv_archv2/lodo/P"), "G": ("cv_archv2/lodo/G",)}


class PrefitCheckError(RuntimeError):
    """A pre-claim check of the pinned NEON states failed; the look must not be claimed."""


def reset_feature_caches() -> None:
    """B-5: clear every id()-keyed cache of the NEON featurisers (from outside the fit modules)."""
    from sentinel.models.microbe import baselines as B
    from sentinel.models.microbe import features as F
    from sentinel.models.microbe import niche as NI
    from sentinel.models.microbe import v4mr as VM

    for c in (B._V4_CACHE, B._SE_CACHE, F._GC_CACHE, NI._UT_CACHE, VM._RC_CACHE, VM._X_CACHE, VM._STACK_CACHE,
              VM._MO_CACHE):
        c.clear()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def members(name: str) -> list:
    return name[4:].split("+") if name.startswith("ens_") else [name]


def prefit_dir(fr: dict) -> Path:
    d = Path(fr["prefit"]["dir"])
    return d if d.is_absolute() else paths.RUNS_ROOT / d


def domains(split_file: Path | None = None) -> list:
    """The 19 development domains of the stamped LODO scheme (``microbe_split.json``)."""
    f = Path(split_file) if split_file else paths.REPO_ROOT / "docs" / "preregistration" / "microbe_split.json"
    return sorted(s["name"].split("=", 1)[1] for s in json.loads(f.read_text())["schemes"]["lodo"])


def library_versions() -> dict:
    import numpy
    import scipy
    import sklearn
    import xgboost

    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__}


# ------------------------------------------------------------------------------------------------ R5: parts
def load_parts(fr: dict, parts) -> dict:
    """{part: manifest} for ``parts`` only. Each manifest must hash to its FREEZE pin; the hashed bytes are parsed
    (F14), so the content checked is the content used."""
    pins = (fr.get("prefit") or {}).get("manifests") or {}
    out = {}
    for part in parts:
        pin = pins.get(part)
        if not pin:
            raise PrefitCheckError(f"the freeze pins no pre-fit manifest for {part}")
        p = Path(pin["path"])
        f = p if p.is_absolute() else paths.RUNS_ROOT / p
        if not f.is_file():
            raise PrefitCheckError(f"pre-fit manifest {f} is missing")
        raw = f.read_bytes()
        if sha_bytes(raw) != str(pin["sha256"]).lower():
            raise PrefitCheckError(f"pre-fit manifest {f} differs from its pin")
        out[part] = json.loads(raw)
    return out


def required_parts(fr: dict) -> tuple:
    return P_PARTS + (G_PARTS if fr.get("model_geo") else ())


EXTRA = "extra|"                                         # key prefix of the deviations-02 manifests


def split_part(key: str) -> tuple[bool, str, str]:
    """(is_extra, family, route) of a manifest key: ``P:timeout`` or ``extra|P:timeout``."""
    extra = key.startswith(EXTRA)
    fam, route = key[len(EXTRA):].split(":") if extra else key.split(":")
    return extra, fam, route


def load_extra_parts(fr: dict, parts) -> dict:
    """{``extra|part``: manifest} of the deviations-02 baselines, each hashed against ``prefit.extra_manifests``."""
    sub = {"prefit": {"manifests": (fr.get("prefit") or {}).get("extra_manifests") or {}}}
    return {EXTRA + k: v for k, v in load_parts(sub, parts).items()}


def required_extra_parts(fr: dict) -> tuple:
    from sentinel.models.microbe import seed_rule as SR

    return tuple(sorted({f"{u['family']}:{u['route']}" for u in SR.extra_units(fr)}))


def all_parts(fr: dict) -> dict:
    """Every manifest the FREEZE requires: the main parts and the deviations-02 parts."""
    return {**load_parts(fr, required_parts(fr)), **load_extra_parts(fr, required_extra_parts(fr))}


# ------------------------------------------------------------------------------------------------ R1: coverage
def required_units(fr: dict, doms: list | None = None) -> dict:
    """{part: {(domain, model): spec}} that the FREEZE needs. P: the members of ``model.name`` and
    ``model.comparators`` on both routes. G: ``geo_look.model_names`` through the family-G tier-0 choice. Seeds by
    ``archv2.stochastic``; every development domain."""
    from sentinel.data.microbe_geo import GEO_TARGETS
    from sentinel.models.microbe import archv2 as AV
    from sentinel.models.microbe import geo_look as GEO
    from sentinel.models.microbe.design import TARGET_NAMES

    doms = doms or domains()
    m = fr["model"]
    out: dict = {}
    pm: list = []
    for nm in [m["name"], *m["comparators"]]:
        pm += [x for x in members(nm) if x not in pm]
    for route in ("timeout", "reserve"):
        params = {} if route == "timeout" else {"descriptors": False}
        out[f"P:{route}"] = {(g, x): {"seeds": (0, 1, 2) if AV.stochastic(x) else (0,), "targets": list(TARGET_NAMES),
                                      "params": params, "track": m["track"]} for g in doms for x in pm}
    if fr.get("model_geo"):
        mg = fr["model_geo"]
        gm: list = []
        for nm in GEO.model_names(mg, GEO.tier0_choice(mg["track"])):
            gm += [x for x in members(nm) if x not in gm]
        out["G:timeout"] = {(g, x): {"seeds": (0, 1, 2) if AV.stochastic(x) else (0,), "targets": list(GEO_TARGETS),
                                     "params": {}, "track": mg["track"]} for g in doms for x in gm}
    return out


def required_extra_units(fr: dict, doms: list | None = None) -> dict:
    """{``extra|part``: {(domain, model): spec}} of the deviations-02 baselines (their own targets only; the plan of
    ``seed_rule.extra_units``, deviations 06)."""
    from sentinel.models.microbe import seed_rule as SR

    doms = doms or domains()
    out: dict = {}
    by: dict = {}
    for u in SR.extra_units(fr):
        by.setdefault((u["family"], u["route"], u["model"]), []).append(u)
    for (fam, route, m), us in by.items():
        spec = {"seeds": tuple(sorted(int(u["seed"]) for u in us)), "targets": list(us[0]["targets"]),
                "params": us[0]["params"], "track": us[0]["track"]}
        for g in doms:
            out.setdefault(f"{EXTRA}{fam}:{route}", {})[(g, m)] = spec
    return out


def check_coverage(fr: dict, mans: dict, doms: list | None = None) -> dict:
    req = {**required_units(fr, doms), **required_extra_units(fr, doms)}
    bad, n = [], 0
    for part, units in req.items():
        _, fam, route = split_part(part)
        man = mans.get(part)
        if man is None:
            bad.append(f"{part}: no manifest")
            continue
        have: dict = {}
        for e in man["units"].values():
            have.setdefault((e["domain"], e["model"]), []).append(e)
        for (g, x), spec in units.items():
            ents = have.get((g, x), [])
            seeds = tuple(sorted(int(e["seed"]) for e in ents))
            if seeds != spec["seeds"]:
                bad.append(f"{part} {g} {x}: seeds {seeds}, the FREEZE needs {spec['seeds']}")
            for e in ents:
                if (e["family"], e["route"]) != (fam, route) or list(e["targets"]) != spec["targets"] \
                        or (e.get("params") or {}) != spec["params"]:
                    bad.append(f"{part} {g} {x} seed {e['seed']}: family, route, targets or params differ")
                n += 1
    if bad:
        raise PrefitCheckError(f"R1 coverage: {len(bad)} faults, e.g. {bad[:6]}")
    return {"units_checked": n, "parts": sorted(req)}


# ------------------------------------------------------------------------------------------------ R2: pins
def code_pin_rows(registry_path: Path | None = None) -> dict:
    reg = Path(registry_path) if registry_path else paths.REGISTRY_PATH
    out = {}
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                if CODE_PIN_EXPERIMENT in line:
                    r = json.loads(line)
                    if r.get("experiment") == CODE_PIN_EXPERIMENT and r.get("workstream") == "M3-microbe":
                        out[r["id"]] = r
    return out


def check_pins(fr: dict, mans: dict, *, repo: Path | None = None, registry_path: Path | None = None) -> dict:
    from sentinel.models.microbe import testlook as TL

    repo = Path(repo) if repo else paths.REPO_ROOT
    rows = code_pin_rows(registry_path)
    named = (fr.get("prefit") or {}).get("code_pin_row")
    bad = []
    if not named or named not in rows:
        bad.append(f"the FREEZE must name a registered {CODE_PIN_EXPERIMENT} row (prefit.code_pin_row = {named!r})")
    cur = {f: sha_file(repo / f) for f in FIT_MODULES + EXTRA_FIT_MODULES}
    used = {e.get("code_pin_row") for man in mans.values() for e in man["units"].values()}
    used_extra = {e.get("code_pin_row") for part, man in mans.items() if split_part(part)[0]
                  for e in man["units"].values()}
    geo_dev_now = TL.content_pin("processed/microbe_wq_geo", ["dev_targets.parquet", "ids.json"])
    wq_frozen = ((fr.get("data_snapshots") or {}).get("microbe_wq") or {}).get("content_sha256")
    for rid in sorted({named, *used} - {None}):
        r = rows.get(rid)
        if r is None:
            bad.append(f"code-pin row {rid} is not in the registry")
            continue
        files = (r.get("extra") or {}).get("files") or {}
        mods = FIT_MODULES + (EXTRA_FIT_MODULES if rid == named or rid in used_extra else ())
        diff = [f for f in mods if files.get(f) != cur[f]]
        if diff:
            bad.append(f"code-pin row {rid}: fit/transform modules differ from the current files: {diff}")
        data = (r.get("extra") or {}).get("data_content_sha256") or {}
        if data.get("microbe_wq") != wq_frozen:
            bad.append(f"code-pin row {rid}: microbe_wq differs from the FREEZE's data pin")
        if data.get("microbe_wq_geo_dev") != geo_dev_now:
            bad.append(f"code-pin row {rid}: the GEO development tables differ from the current files")
    if None in used:
        bad.append("a unit records no code_pin_row")
    if bad:
        raise PrefitCheckError(f"R2 pins: {bad[:6]}")
    return {"rows": sorted({named, *used} - {None}), "fit_modules": cur}


# ------------------------------------------------------------------------------------------------ R4: training rows
def train_ids(design, domain: str, route: str, track: str) -> np.ndarray:
    """Development events outside ``domain``: DP1.20141.002 before 2024; on the ``timeout`` route of the
    ``lodo_x001`` track also .001 from 2017. The reserve route never adds .001 rows (protocol §10 C1)."""
    S = design.samples
    src = S["source_product"].astype(str)
    date = pd.to_datetime(S["collect_date"])
    ok = (src == "DP1.20141.002") & (date < pd.Timestamp("2024-01-01"))
    if route == "timeout" and track == "lodo_x001":
        ok = ok | ((src == "DP1.20141.001") & (date >= pd.Timestamp("2017-01-01")))
    ok = ok & (S["domain_id"].astype(str) != domain)
    return S.index[ok.to_numpy()].to_numpy()


def own_rows(design, domain: str, route: str, track: str) -> np.ndarray:
    """The development events of ``domain`` itself (the rows its LODO state never saw)."""
    S = design.samples
    src = S["source_product"].astype(str)
    date = pd.to_datetime(S["collect_date"])
    ok = (src == "DP1.20141.002") & (date < pd.Timestamp("2024-01-01"))
    if route == "timeout" and track == "lodo_x001":
        ok = ok | ((src == "DP1.20141.001") & (date >= pd.Timestamp("2017-01-01")))
    ok = ok & (S["domain_id"].astype(str) == domain)
    return S.index[ok.to_numpy()].to_numpy()


def ids_hashes(ids) -> tuple[str, str]:
    """(order-dependent hash as ``prefit.fit_state`` writes it, sorted-set hash)."""
    ids = list(map(str, ids))
    return sha_bytes("|".join(ids).encode()), sha_bytes("|".join(sorted(ids)).encode())


def track_of(fr: dict, fam: str) -> str:
    return fr["model"]["track"] if fam == "P" else fr["model_geo"]["track"]


def check_training_rows(fr: dict, mans: dict, designs: dict) -> dict:
    bad, sets = [], {}
    for part, man in mans.items():
        _, fam, route = split_part(part)
        track = track_of(fr, fam)
        cache: dict = {}
        for k, e in man["units"].items():
            g = e["domain"]
            if g not in cache:
                ids = train_ids(designs[fam], g, route, track)
                cache[g] = (*ids_hashes(ids), len(ids))
            if e.get("train_ids_sha256") != cache[g][0] or int(e.get("n_train", -1)) != cache[g][2]:
                bad.append(f"{part} {k}: training ids differ from {route}/{track} domain {g}")
        sets[part] = {g: {"order_sha256": v[0], "sorted_sha256": v[1], "n": v[2]} for g, v in sorted(cache.items())}
    if bad:
        raise PrefitCheckError(f"R4 training rows: {len(bad)} faults, e.g. {bad[:6]}")
    return sets


# ------------------------------------------------------------------------------------------------ R3: rehearsal
def _oof(fam: str, model: str, seed: int, stochastic: bool) -> pd.DataFrame | None:
    base = paths.RUNS_ROOT / "microbe"
    name = f"{model}_seed{seed}.parquet" if stochastic else f"{model}.parquet"
    for d in OOF_DIRS[fam]:
        f = base / d / name
        if f.is_file():
            return pd.read_parquet(f)
    return None


def rehearse(fr: dict, mans: dict, designs: dict, *, compare_oof: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load every pinned state and predict its own domain's development rows. Returns (long table of the predictions,
    report). Raises on a load or predict failure, or on a difference from the development OOF above
    the bound of :func:`oof_gap` (``timeout`` route; the reserve route has no OOF)."""
    import time

    from sentinel.models.microbe import archv2 as AV
    from sentinel.models.microbe import prefit as PF

    t0 = time.time()
    base = prefit_dir(fr)
    rows, bad, gaps, worst, worst_ulps, worst_share = [], [], [], 0.0, 0.0, 0.0
    oof_cache: dict = {}
    from sentinel.models.microbe import prefit_extra as PX

    last_fam = None
    for part, man in sorted(mans.items()):
        extra, fam, route = split_part(part)
        track = track_of(fr, fam)
        d = designs[fam]
        if fam != last_fam:                            # B-5: a new design, so no cached table of the last one
            reset_feature_caches()
            last_fam = fam
        for k in sorted(man["units"]):
            e = man["units"][k]
            try:
                if extra:
                    st = PX.load_extra(base / e["path"], e["sha256"], name=e["model"], seed=int(e["seed"]))
                    p = PX.predict_extra(st, d, own_rows(d, e["domain"], route, track))
                else:
                    st = PF.load_state(base / e["path"], e["sha256"], name=e["model"], seed=int(e["seed"]))
                    p = PF.predict_state(st, d, own_rows(d, e["domain"], route, track))
            except Exception as ex:                    # noqa: BLE001 — every failure is a refusal, reported
                bad.append(f"{part} {k}: {type(ex).__name__}: {ex}")
                continue
            long = p.reset_index().melt(id_vars="sample_id", var_name="target", value_name="value")
            long.insert(0, "unit", f"{part}|{k}")
            rows.append(long)
            if compare_oof and route == "timeout":
                key = (fam, e["model"], int(e["seed"]))
                if key not in oof_cache:
                    oof_cache[key] = _oof(fam, e["model"], int(e["seed"]), AV.stochastic(e["model"]))
                oof = oof_cache[key]
                if oof is None:
                    gaps.append(f"{part} {e['model']} seed {e['seed']}: no development OOF file")
                    continue
                ref = oof.reindex(p.index)[list(p.columns)].to_numpy(float)
                got = p.to_numpy(float)
                if (np.isfinite(ref) != np.isfinite(got)).any():
                    bad.append(f"{part} {k}: missing values differ from the development OOF")
                    continue
                g = oof_gap(ref, got)
                worst, worst_ulps = max(worst, g["max_abs"]), max(worst_ulps, g["max_ulps"])
                worst_share = max(worst_share, g["max_share_of_bound"])
                if not g["ok"]:
                    bad.append(f"{part} {k}: differs from the development OOF by {g['max_abs']:.3g} "
                               f"({g['max_ulps']:.0f} float32 ulps)")
    if bad:
        raise PrefitCheckError(f"R3 rehearsal: {len(bad)} faults, e.g. {bad[:6]}")
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["unit", "sample_id", "target",
                                                                                  "value"])
    rep = {"units": int(sum(len(m["units"]) for m in mans.values())), "values": int(len(table)),
           "max_abs_diff_vs_oof": worst, "max_ulps_vs_oof": worst_ulps, "max_share_of_oof_bound": worst_share,
           "oof_gaps": sorted(set(gaps)), "seconds": round(time.time() - t0, 1),
           "libraries": library_versions()}
    return table, rep


def oof_gap(ref: np.ndarray, got: np.ndarray) -> dict:
    """B-4: the rehearsal against the development OOF, value by value. Some references were computed and stored in
    float32, so a fixed absolute 1e-5 is too tight at large magnitudes (35 float32 ulps were already seen at a value
    of 2.1). The bound is ``TOL_OOF + TOL_OOF_ULPS · ulp32(|ref|)``: the float32 spacing at each reference's
    magnitude, with an absolute floor for values near zero. Returns the largest gap, in absolute terms, in float32
    ulps and as a share of the bound, and whether every value is within it.

    **Headroom near zero** (Y-1 verify N-6). For |ref| below about 0.1 the ulp term is negligible, and the bound is the
    absolute 1e-5. There the ridge references' gaps have reached about half the bound, a margin of about 2×, against
    about 5× at larger magnitudes. The decision rests on the share of the bound, never on the ulp count: near zero a
    tiny gap is many ulps. The closure records the largest share, and the reviewer confirms it."""
    ref, got = np.asarray(ref, float), np.asarray(got, float)
    both = np.isfinite(ref) & np.isfinite(got)
    if not both.any():
        return {"max_abs": 0.0, "max_ulps": 0.0, "max_share_of_bound": 0.0, "ok": True}
    gap = np.abs(ref[both] - got[both])
    ulp = np.spacing(np.abs(ref[both]).astype(np.float32)).astype(float)
    bound = TOL_OOF + TOL_OOF_ULPS * ulp
    return {"max_abs": float(gap.max()), "max_ulps": float(np.max(gap / ulp)),
            "max_share_of_bound": float(np.max(gap / bound)), "ok": bool((gap <= bound).all())}


def compare_rehearsals(now: pd.DataFrame, closed: pd.DataFrame) -> float:
    """Largest absolute difference between two rehearsal tables; raises when the keys differ or a value moves by more
    than :data:`TOL_CLOSED`."""
    key = ["unit", "sample_id", "target"]
    a = now.set_index(key)["value"].sort_index()
    b = closed.set_index(key)["value"].sort_index()
    if not a.index.equals(b.index):
        raise PrefitCheckError("R3 rehearsal: the units, rows or targets differ from the closed rehearsal")
    x, y = a.to_numpy(float), b.to_numpy(float)
    if (np.isfinite(x) != np.isfinite(y)).any():
        raise PrefitCheckError("R3 rehearsal: missing values differ from the closed rehearsal")
    ok = np.isfinite(x)
    diff = float(np.max(np.abs(x[ok] - y[ok]))) if ok.any() else 0.0
    if diff > TOL_CLOSED:
        raise PrefitCheckError(f"R3 rehearsal: predictions moved by {diff:.3g} since the pre-fit closed")
    return diff


# ------------------------------------------------------------------------------------------------ R6: the closed record
def closed_record(fr: dict) -> dict:
    """The ``PREFIT_CLOSED.json`` the FREEZE pins: it exists, is 0444, hashes to the FREEZE's pin, and lists the same
    manifest hashes as the FREEZE; every pinned manifest is 0444."""
    pf = fr.get("prefit") or {}
    pin = pf.get("closed") or {}
    f = prefit_dir(fr) / CLOSED_NAME
    if not pin or not f.is_file():
        raise PrefitCheckError(f"R6: no closed pre-fit record ({f}) pinned in the FREEZE")
    if os.stat(f).st_mode & 0o777 != 0o444 or sha_file(f) != str(pin.get("sha256", "")).lower():
        raise PrefitCheckError("R6: the closed record is not read-only or differs from the FREEZE's pin")
    rec = json.loads(f.read_text())
    want = {p: v["sha256"] for p, v in (pf.get("manifests") or {}).items()}
    want_x = {p: v["sha256"] for p, v in (pf.get("extra_manifests") or {}).items()}
    if rec.get("manifests") != want or (rec.get("extra_manifests") or {}) != want_x:
        raise PrefitCheckError("R6: the closed record and the FREEZE pin different manifests")
    for p, v in list((pf.get("manifests") or {}).items()) + list((pf.get("extra_manifests") or {}).items()):
        mp = Path(v["path"])
        mp = mp if mp.is_absolute() else paths.RUNS_ROOT / mp
        if os.stat(mp).st_mode & 0o777 != 0o444:
            raise PrefitCheckError(f"R6: manifest {mp} is not read-only")
    return rec


# ------------------------------------------------------------------------------------------------ B-2: the writers
def dev_folds(design, man: dict, route: str, track: str) -> list:
    """One fold per domain of the manifest: test = the domain's own development rows (what the rehearsal predicts),
    train = the unit's training rows. The look's prediction half runs on these before the claim."""
    from sentinel.models.microbe.splits import Fold

    out = []
    for g in sorted({e["domain"] for e in man["units"].values()}):
        te = own_rows(design, g, route, track)
        if len(te):
            out.append(Fold(f"{route}|domain={g}", train_ids(design, g, route, track), te))
    return out


def _rehearsal_frames(table: pd.DataFrame) -> dict:
    """{(part, model, seed): frame [sample x target]} from the rehearsal's long table."""
    out = {}
    for unit, g in table.groupby("unit", sort=False):
        rest, model, seed = unit.rsplit("|", 2)
        part = EXTRA + rest[len(EXTRA):].split("|", 1)[0] if unit.startswith(EXTRA) else rest.split("|", 1)[0]
        f = g.pivot(index="sample_id", columns="target", values="value")
        key = (part, model, int(seed))
        out[key] = pd.concat([out[key], f]) if key in out else f
    return out


def rehearse_writers(fr: dict, mans: dict, designs: dict, table: pd.DataFrame, out: Path) -> dict:
    """NEON delta review B-2: the look's prediction half, run before the claim on development folds, into ``out``.

    - P: ``seed_rule.write_p``, the function the claim calls (every model's seed mean and seeds; the strongest
      simple baselines' seed mean and seeds; ``prefit_extra.predict_baselines``; ``seed_rule.predict_pinned_seeds``).
    - H-GEO, when frozen: ``geo_look.predict``, as the claim calls it.

    Every written frame must equal the rehearsal's predictions of the same pinned states, combined by the same rule
    (``seed_rule.combine``), within the stamped B-4 bound of :func:`oof_gap` (lead ruling D4-5; Y-1). The bound is
    1e-5 + 128 float32 ulps of the rehearsal's value. A tighter one refuses correct writers: float32 member
    predictions are averaged in float32 by the writer, but in float64 from a rehearsal table that also holds float64
    units. Raises on any failure or difference."""
    from sentinel.models.microbe import seed_rule as SR
    from sentinel.models.microbe.design import TARGET_NAMES

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    exp = _rehearsal_frames(table)
    main = {k: v for k, v in mans.items() if not split_part(k)[0]}
    xm = {k[len(EXTRA):]: v for k, v in mans.items() if split_part(k)[0]}
    bad, n, share = [], [0], [0.0]

    def expect(part, model):
        got = {s: f for (p, m, s), f in exp.items() if p == part and m == model}
        if not got:
            raise PrefitCheckError(f"B-2: the rehearsal holds no prediction of {model} in {part}")
        return got

    def compare(path: Path, want: pd.DataFrame, cols):
        n[0] += 1
        if not path.is_file():
            bad.append(f"{path.name}: not written")
            return
        got = pd.read_parquet(path)
        if sorted(map(str, got.index)) != sorted(map(str, want.index)) or not set(cols) <= set(got.columns):
            bad.append(f"{path.name}: rows or columns differ from the rehearsal")
            return
        a = got.loc[want.index, list(cols)].to_numpy(float)
        b = want[list(cols)].to_numpy(float)
        if (np.isfinite(a) != np.isfinite(b)).any():
            bad.append(f"{path.name}: missing values differ from the rehearsal")
            return
        g = oof_gap(b, a)                              # Y-1: the stamped B-4 bound, as against the development OOF
        share[0] = max(share[0], g["max_share_of_bound"])
        if not g["ok"]:
            bad.append(f"{path.name}: values differ from the rehearsal by {g['max_abs']:.3g} "
                       f"({g['max_ulps']:.0f} float32 ulps; beyond the B-4 bound)")

    def check(fam, route, names, prefix, targets):
        part = f"{fam}:{route}"
        for nm in names:
            mean, per = SR.combine(nm, {m: expect(part, m) for m in SR.members(nm)})
            compare(out / f"{prefix}{nm}.parquet", mean, targets)
            for sd, w in per.items():
                compare(out / f"{prefix}{nm}__seed{sd}.parquet", w, targets)
        per_t = {}
        for t, (kind, m) in SR.baseline_source(fr, fam).items():
            if kind == "descriptive":
                continue
            per_t[t] = (SR.combine(m, {mm: expect(part, mm) for mm in SR.members(m)})[1] if kind == "main"
                        else expect(EXTRA + part, m))
        for sd in sorted({x for v in per_t.values() for x in v}):
            w = pd.DataFrame({t: (v[sd] if sd in v else v[min(v)])[t] for t, v in per_t.items()})
            compare(out / f"{prefix}ssb__seed{sd}.parquet", w, list(w.columns))
        if per_t:
            w = pd.DataFrame({t: sum(f[t] for f in v.values()) / len(v) for t, v in per_t.items()})
            compare(out / f"{prefix}ssb.parquet", w, list(w.columns))

    reset_feature_caches()
    track = fr["model"]["track"]
    folds = {r: dev_folds(designs["P"], main[f"P:{r}"], r, track) for r in ("timeout", "reserve") if f"P:{r}" in main}
    try:
        SR.write_p(fr, designs["P"], folds, out, main, xm)
    except Exception as ex:                            # noqa: BLE001 — a writer failure is a refusal, reported
        raise PrefitCheckError(f"B-2: the P prediction half failed before the claim: {type(ex).__name__}: {ex}") from ex
    for r in folds:
        check("P", r, [fr["model"]["name"], *fr["model"]["comparators"]], f"{r}__", list(TARGET_NAMES))
    if fr.get("model_geo") and "G:timeout" in main:
        from sentinel.data.microbe_geo import GEO_TARGETS
        from sentinel.models.microbe import geo_look as GEO

        reset_feature_caches()
        gf = dev_folds(designs["G"], main["G:timeout"], "timeout", fr["model_geo"]["track"])
        try:
            names = GEO.predict(fr, "rehearsal", designs["G"], gf, out)
        except Exception as ex:                        # noqa: BLE001
            raise PrefitCheckError(f"B-2: the GEO prediction half failed before the claim: {type(ex).__name__}: "
                                   f"{ex}") from ex
        check("G", "timeout", names, GEO.PREFIX, list(GEO_TARGETS))
    reset_feature_caches()
    if bad:
        raise PrefitCheckError(f"B-2: {len(bad)} written frames differ, e.g. {bad[:6]}")
    return {"frames_checked": n[0], "routes": sorted(folds), "geo": bool(fr.get("model_geo") and "G:timeout" in main),
            "max_share_of_b4_bound": share[0]}


def check_before_claim(fr: dict, *, designs: dict | None = None) -> dict:
    """Everything above, for the parts the FREEZE requires (P always, G when ``model_geo`` is frozen), before the
    claim. A failure refuses the look; nothing is burned."""
    rec = closed_record(fr)
    mans = all_parts(fr)
    cov = check_coverage(fr, mans)
    pins = check_pins(fr, mans)
    if designs is None:
        designs = development_designs(fr)
    rows = check_training_rows(fr, mans, designs)
    libs = library_versions()
    if libs != rec.get("libraries"):
        raise PrefitCheckError(f"R3: library versions {libs} differ from the closed record {rec.get('libraries')}")
    table, rep = rehearse(fr, mans, designs, compare_oof=True)
    rf = prefit_dir(fr) / REHEARSAL_NAME
    if sha_file(rf) != rec.get("rehearsal_sha256"):
        raise PrefitCheckError("R3: the closed rehearsal table differs from its record")
    drift = compare_rehearsals(table, pd.read_parquet(rf))
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="m3_prefit_writers_"))
    try:                                               # B-2: the look's prediction half, on development folds
        writers = rehearse_writers(fr, mans, designs, table, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    reset_feature_caches()                             # B-5: the claim starts from empty caches
    return {"coverage": cov, "pins": pins["rows"], "training_rows_domains": {p: len(v) for p, v in rows.items()},
            "rehearsal": {**rep, "max_abs_diff_vs_closed": drift}, "writers": writers}


def development_designs(fr: dict) -> dict:
    """The development designs of the pre-fit (no holdout, no protected row): P by its track; G with the GEO
    development targets attached."""
    from sentinel.models.microbe import archv2 as AV
    from sentinel.models.microbe.design import load_design

    out = {"P": load_design(with_release_v1=(fr["model"]["track"] == "lodo_x001"))}
    if fr.get("model_geo"):
        out["G"] = AV.attach_master(load_design(with_release_v1=(fr["model_geo"]["track"] == "lodo_x001")))
    return out
