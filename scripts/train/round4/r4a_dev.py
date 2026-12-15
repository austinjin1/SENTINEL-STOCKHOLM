#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R4-A VIA-E development cross-validation (M3 round 4). DEVELOPMENT ROWS ONLY.

No stamp is required: this is development-track work and it logs no label, no test number and no
claim. ``design.load_design`` is called without ``allow_holdout`` and ``microbe_geo.load_dev_targets``
refuses protected ids, so a holdout or reserve label cannot enter.

**Work unit** = (scheme, arm, seed, fold). Each unit writes one ``.npz`` of its held-out
predictions and its own timings, then exits; a unit already on disk is skipped. That makes the
run chunked and resumable, and ``--max-hours`` stops the process cleanly between units so no GPU
segment exceeds the 2 h bound.

Schemes (all development, all grouped by domain):
  ``lodo``                in-release leave-one-domain-out -- the round-3 primary track
  ``release_002_to_001``  train on .002 outside the domain, test on .001 inside it
  ``release_001_to_002``  the reverse

Arms: ``viae.ARMS`` holds the 4 counted configurations (``viae_randphi`` is the decisive, equal-capacity
control); ``viae.ARMS_DESCRIPTIVE`` holds ``viae_seqoff``, which is NOT counted and NOT usable for
attribution -- it adds 8.24M free parameters and an unseen window does not contribute zero.

    python -m sentinel.core.gpu --name m3r4_viae --min-free-mb 4000 -- \
        python -B scripts/train/round4/r4a_dev.py --scheme lodo --arm viae --seeds 0 --max-hours 1.9
    python -B scripts/train/round4/r4a_dev.py --score      # merge + registry rows, no GPU
"""

from __future__ import annotations

import os

THREADS = int(os.environ.get("SENTINEL_THREADS", "4"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(THREADS))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]   # scripts/train/round4/<file> -> repo root
sys.path.insert(0, str(REPO))

PREP = Path("/shared/data03/bcheng/microbe_r4/prep")
OUT = Path("/shared/data03/bcheng/microbe_r4/dev")
SCHEMES = ("lodo", "release_002_to_001", "release_001_to_002")
KCAP = 4096          # top-abundance windows kept per sample (mass retained is recorded)
EXPERIMENT = "microbe_round4/r4a_dev"


# --------------------------------------------------------------------------------------- data
def load_prep():
    w = np.load(PREP / "windows.npz")
    s = np.load(PREP / "sets.npz", allow_pickle=True)
    meta = json.loads((PREP / "meta.json").read_text())
    return w, s, meta


def sample_sets(s, order):
    """Per-sample (window index, count) arrays in the order of ``order``."""
    sid = pd.Series(np.arange(len(s["sample_id"])), index=s["sample_id"].astype(str))
    indptr, indices, data = s["indptr"], s["indices"], s["data"]
    out = []
    for q in order:
        r = sid.get(str(q))
        if r is None:
            out.append((np.zeros(0, np.int32), np.zeros(0, np.float32)))
            continue
        a, b = int(indptr[r]), int(indptr[r + 1])
        out.append((indices[a:b].astype(np.int32), data[a:b].astype(np.float32)))
    return out


def cap(sets, k: int = KCAP):
    """Keep each sample's top-``k`` windows by read count. Returns the sets and the mass retained."""
    kept, mass = [], []
    for idx, cnt in sets:
        tot = float(cnt.sum())
        if len(idx) > k:
            o = np.argsort(-cnt)[:k]
            idx, cnt = idx[o], cnt[o]
        kept.append((idx, cnt))
        mass.append(1.0 if tot <= 0 else float(cnt.sum()) / tot)
    return kept, float(np.mean(mass))


def batches(sets, rows, bs, rng=None):
    order = np.arange(len(rows))
    if rng is not None:
        rng.shuffle(order)
    for i in range(0, len(order), bs):
        yield order[i:i + bs]


def pack(sets, sel, phi, device, clusters=None, rng=None, vd=0.0, emb=None):
    """Pad a batch of sets to [B,K,*] tensors on ``device``."""
    import torch

    ws = []
    for j in sel:
        idx, cnt = sets[j]
        if vd > 0 and rng is not None and len(idx):
            from sentinel.models.microbe_r4.viae import vocab_dropout
            cnt = vocab_dropout(cnt, clusters[idx], rng, vd)
            m = cnt > 0
            idx, cnt = idx[m], cnt[m]
        ws.append((idx, cnt))
    K = max(1, max(len(i) for i, _ in ws))
    B = len(ws)
    w = np.zeros((B, K), np.float32)
    mask = np.zeros((B, K), np.float32)
    gi = np.zeros((B, K), np.int64)
    for b, (idx, cnt) in enumerate(ws):
        n = len(idx)
        if n:
            w[b, :n] = cnt
            mask[b, :n] = 1.0
            gi[b, :n] = idx
    gi_t = torch.from_numpy(gi).to(device)
    mask_t = torch.from_numpy(mask).to(device)
    w_t = torch.from_numpy(w).to(device)
    # `phi` is the frozen lookup table for phi="real" AND for phi="random" — the two differ only in
    # what the table holds, so the arithmetic from here on is identical. `emb` is used only by the
    # descriptive phi="learned" arm.
    phi_t = emb(gi_t) if emb is not None else phi[gi_t]
    return phi_t, w_t, mask_t


# ------------------------------------------------------------------------------------- fitting
def fit_fold(arm_cfg, phi_all, clusters, sets, samples, Y, tr_ids, te_ids, targets, seed, device,
             unit, log=print):
    import torch
    from sentinel.models.microbe import splits
    from sentinel.models.microbe_r4.viae import SetEncoder, masked_mse

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit_ids, val_ids = splits.inner_validation(samples, tr_ids, frac=0.15, seed=seed, unit=unit)
    pos = pd.Series(np.arange(len(samples)), index=samples.index.astype(str))
    i_fit = pos.reindex([str(i) for i in fit_ids]).to_numpy()
    i_val = pos.reindex([str(i) for i in val_ids]).to_numpy()
    i_te = pos.reindex([str(i) for i in te_ids]).to_numpy()

    mu = np.nanmean(Y[i_fit], axis=0)
    sd = np.nanstd(Y[i_fit], axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Z = (Y - mu) / sd
    Zm = np.isfinite(Z).astype(np.float32)
    Z = np.nan_to_num(Z)

    T = len(targets)
    emb = None
    phi_use = phi_all
    mode = arm_cfg["phi"]
    if mode == "random":
        # DECISIVE control: equal capacity (zero extra parameters), identical pooling arithmetic,
        # marginal moments matched per dimension. Only the window->vector association is destroyed.
        from sentinel.models.microbe_r4.viae import frozen_random_phi

        phi_use = torch.from_numpy(frozen_random_phi(phi_all.cpu().numpy(), seed)).to(device)
        log(f"      randphi: frozen random table {tuple(phi_use.shape)}, 0 trainable parameters")
    elif mode == "learned":
        # DESCRIPTIVE ONLY (viae.ARMS_DESCRIPTIVE): adds 8.24M free parameters, and does NOT make an
        # unseen window contribute zero. Not usable for attribution.
        seen = np.zeros(phi_all.shape[0], bool)
        for j in i_fit:
            seen[sets[j][0]] = True
        emb = torch.nn.Embedding(phi_all.shape[0], 64).to(device)
        torch.nn.init.normal_(emb.weight, std=0.1)
        with torch.no_grad():
            emb.weight[torch.from_numpy(~seen).to(device)] = 0.0
        log(f"      seq-off (DESCRIPTIVE, capacity-confounded): {int(seen.sum())} of {len(seen)} "
            f"windows seen in the fit rows; +{emb.weight.numel()} free parameters")
    elif mode != "real":
        raise SystemExit(f"unknown phi mode {mode!r}")

    net = SetEncoder(d_in=64, n_targets=T, multi=arm_cfg["multi"]).to(device)
    params = list(net.parameters()) + ([] if emb is None else list(emb.parameters()))
    n_extra = 0 if emb is None else int(emb.weight.numel())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-3)
    vd = 0.30 if arm_cfg["vd"] else 0.0
    best, best_state, bad = np.inf, None, 0
    Zt = torch.from_numpy(Z.astype(np.float32)).to(device)
    Mt = torch.from_numpy(Zm).to(device)
    t0 = time.time()
    # SENTINEL_R4_EPOCHS exists only so a code smoke test can run in seconds on CPU; the fitted
    # runs leave it unset and use 200 epochs with patience 20, as declared.
    n_epochs = int(os.environ.get("SENTINEL_R4_EPOCHS", "200"))
    for ep in range(n_epochs):
        net.train()
        for sel in batches(sets, i_fit, 24, rng):
            idx = i_fit[sel]
            p, w, m = pack(sets, idx, phi_use, device, clusters, rng, vd, emb)
            loss, _ = masked_mse(net(p, w, m), Zt[idx], Mt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tot, cnt = 0.0, 0.0
            for sel in batches(sets, i_val, 48):
                idx = i_val[sel]
                p, w, m = pack(sets, idx, phi_use, device, emb=emb)
                d = (net(p, w, m) - Zt[idx]) ** 2 * Mt[idx]
                tot += float(d.sum()); cnt += float(Mt[idx].sum())
            v = tot / max(cnt, 1.0)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        P = np.full((len(i_te), T), np.nan, np.float32)
        for sel in batches(sets, i_te, 48):
            idx = i_te[sel]
            p, w, m = pack(sets, idx, phi_use, device, emb=emb)
            P[sel] = net(p, w, m).cpu().numpy()
    return P * sd + mu, dict(epochs=ep + 1, best_val=best, fit_s=time.time() - t0,
                             phi_mode=mode, extra_params=n_extra,
                             n_fit=len(i_fit), n_val=len(i_val), n_test=len(i_te))


# ---------------------------------------------------------------------------------------- main
def targets_frame(samples):
    from sentinel.data import microbe_geo
    from sentinel.models.microbe import design

    prim = samples[list(design.TARGET_NAMES)]
    # Review m6: NO silent 16 -> 8 fallback. DG-R4 depends on the GEO determinands, and a bare
    # `except Exception` would swallow a guard or permission refusal as readily as a missing id.
    # ProtectedRowError is re-raised untouched -- it means a holdout/reserve id reached this call and
    # the run must stop, not continue on 8 targets.
    geo = microbe_geo.load_dev_targets(ids=[str(i) for i in samples.index])
    geo = geo[[c for c in microbe_geo.GEO_TARGETS if c in geo.columns]]
    geo.index = samples.index
    out = pd.concat([prim, geo], axis=1)
    want = len(design.TARGET_NAMES) + len(microbe_geo.GEO_TARGETS)
    if out.shape[1] != want:
        raise SystemExit(f"expected {want} targets (8 primary + 8 GEO), got {out.shape[1]}: "
                         f"{list(out.columns)}")
    return out


def run(args) -> int:
    import torch
    from sentinel.models.microbe import design, splits
    from sentinel.models.microbe_r4.viae import ALL_ARMS

    OUT.mkdir(parents=True, exist_ok=True)
    w, s, meta = load_prep()
    phi_np, clusters = w["phi"], w["cluster"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[r4a] device={device} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
          f"prep: {meta['n_samples']} samples, {meta['n_windows']} windows", flush=True)

    d = design.load_design(with_release_v1=True)
    if d.includes_holdout:
        raise SystemExit("refusing: the design includes holdout rows")
    samples = d.samples
    Yf = targets_frame(samples)
    targets = list(Yf.columns)
    Y = Yf.to_numpy(np.float64)
    print(f"[r4a] {len(samples)} rows, {len(targets)} targets: {targets}", flush=True)

    sets_all = sample_sets(s, [str(i) for i in samples.index])
    sets_all, mass = cap(sets_all)
    print(f"[r4a] top-{KCAP} cap retains {mass:.4f} of read mass per sample (mean)", flush=True)
    phi = torch.from_numpy(phi_np).to(device)

    t_start = time.time()
    done = skipped = 0
    for scheme in args.scheme:
        folds = splits.make_folds(samples, scheme)
        unit = "domain"
        print(f"[r4a] scheme {scheme}: {len(folds)} folds", flush=True)
        for arm in args.arm:
            cfg = ALL_ARMS[arm]
            for seed in args.seeds:
                for fi, f in enumerate(folds):
                    p = OUT / f"{scheme}__{arm}__seed{seed}__fold{fi:02d}.npz"
                    if p.exists():
                        skipped += 1
                        continue
                    if (time.time() - t_start) / 3600 > args.max_hours:
                        print(f"[r4a] max-hours reached; {done} units done, resume by re-running",
                              flush=True)
                        return 0
                    t0 = time.time()
                    P, info = fit_fold(cfg, phi, clusters, sets_all, samples, Y, f.train, f.test,
                                       targets, seed, device, unit)
                    np.savez(p, pred=P, test_ids=np.array([str(i) for i in f.test]),
                             targets=np.array(targets), info=json.dumps(info), fold=f.name,
                             mass_retained=mass)
                    done += 1
                    print(f"[r4a] {scheme} {arm} seed{seed} fold{fi:02d} ({f.name}) "
                          f"epochs={info['epochs']} val={info['best_val']:.4f} "
                          f"n_test={info['n_test']} {time.time() - t0:.1f}s", flush=True)
    print(f"[r4a] complete: {done} units fitted, {skipped} already present", flush=True)
    return 0


def score(args) -> int:
    """Merge the per-fold predictions into out-of-fold R^2 per (scheme, arm, seed, target)."""
    from sentinel.core.registry import log_result
    from sentinel.models.microbe import design, splits
    from sentinel.models.microbe_r4 import comparators
    from sentinel.models.microbe_r4.viae import ALL_ARMS, ARMS, r2

    COUNTED_ARMS = set(ARMS)
    ALL_ARM_NAMES = set(ALL_ARMS)

    d = design.load_design(with_release_v1=True)
    Yf = targets_frame(d.samples)
    files = sorted(OUT.glob("*.npz"))
    print(f"[score] {len(files)} prediction files", flush=True)
    acc = {}
    for p in files:
        scheme, arm, seed, fold = p.stem.split("__")
        z = np.load(p, allow_pickle=True)
        key = (scheme, arm, seed)
        acc.setdefault(key, {"ids": [], "pred": [], "targets": list(z["targets"]), "folds": 0,
                             "mass": float(z["mass_retained"])})
        acc[key]["ids"].extend([str(x) for x in z["test_ids"]])
        acc[key]["pred"].append(z["pred"])
        acc[key]["folds"] += 1
    out = []
    n_folds = {}
    for scheme in SCHEMES:
        try:
            n_folds[scheme] = len(splits.make_folds(d.samples, scheme))
        except Exception:
            n_folds[scheme] = None
    print(f"[score] folds per scheme: {n_folds}", flush=True)

    # Re-review C1: `arm` was the ONE unguarded axis of the filename. `scheme` and `seed` are rejected
    # incidentally (an unknown scheme has no fold count so `complete` is False; a malformed seed raises),
    # but `arm` went straight through as `model=arm`, with `counted_arm: False` recording the problem
    # rather than preventing it. A label-leaking oracle file dropped into this directory would have been
    # scored and registered as an ordinary arm. The name is now checked against the registry, and the
    # refusal is total: nothing is scored and nothing is written.
    unknown = sorted({arm for (_, arm, _) in acc if arm not in ALL_ARM_NAMES})
    if unknown:
        raise SystemExit(
            f"refusing to score: {len(unknown)} arm name(s) in {OUT} are in neither viae.ARMS nor "
            f"viae.ARMS_DESCRIPTIVE: {unknown}. Known arms: {sorted(ALL_ARM_NAMES)}. An unrecognised arm "
            f"must not be scored or registered -- it would enter the registry as an ordinary arm and "
            f"could be drawn into a comparator pool. The oracle has its own experiment "
            f"({comparators.ORACLE_EXPERIMENT}) and its own directory ({comparators.ORACLE_DIR}), and "
            f"may not run until its guard is built, pinned and reviewed.")

    for (scheme, arm, seed), a in sorted(acc.items()):
        complete = n_folds.get(scheme) is not None and a["folds"] == n_folds[scheme]
        if not complete:
            print(f"[score] INCOMPLETE {scheme}/{arm}/{seed}: {a['folds']} of "
                  f"{n_folds.get(scheme)} folds -- scored to scores.json, NOT registered", flush=True)
        P = np.vstack(a["pred"])
        ids = a["ids"]
        T = Yf.reindex(ids)[a["targets"]].to_numpy(np.float64)
        for j, t in enumerate(a["targets"]):
            v = r2(T[:, j], P[:, j].astype(np.float64))
            n = int((np.isfinite(T[:, j]) & np.isfinite(P[:, j])).sum())
            if not np.isfinite(v) or n < 10:
                continue
            out.append(dict(scheme=scheme, arm=arm, seed=seed, target=t, r2=v, n=n,
                            folds=a["folds"], complete=complete))
            # Only a COMPLETE cell is registered. A partial fold set gives an out-of-fold R^2 over
            # a subset of domains, which is not the quantity the gate is defined on, and a row that
            # looks like it is would be worse than no row.
            if args.log_registry and complete:
                log_result(workstream="M3-microbe", experiment=EXPERIMENT, model=arm,
                           target=t, metric="r2", value=float(v),
                           split=f"neon_dev/{scheme}_cv", n=n,
                           config={"arm": arm, "seed": int(seed.replace("seed", "")),
                                   "scheme": scheme, "kcap": KCAP, "folds": a["folds"],
                                   "folds_expected": n_folds.get(scheme),
                                   "counted_arm": arm in COUNTED_ARMS,
                                   "side": "candidate",
                                   "label_leaking": False,
                                   "mass_retained": a["mass"]},
                           notes="R4-A VIA-E development out-of-fold; development rows only, "
                                 "no stamp required, no label or test number")
    df = pd.DataFrame(out)
    if len(df):
        print(df.pivot_table(index=["scheme", "target"], columns=["arm", "seed"],
                             values="r2").round(4).to_string(), flush=True)
    (OUT / "scores.json").write_text(json.dumps(out, indent=1))
    print(f"[score] wrote {OUT / 'scores.json'}; registry rows: {bool(args.log_registry)}", flush=True)
    return 0


def main(argv=None) -> int:
    from sentinel.models.microbe_r4.viae import ALL_ARMS

    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    ap.add_argument("--arm", nargs="+", default=["viae"], choices=sorted(ALL_ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--max-hours", type=float, default=1.9)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--log-registry", action="store_true")
    a = ap.parse_args(argv)
    return score(a) if a.score else run(a)


if __name__ == "__main__":
    raise SystemExit(main())
