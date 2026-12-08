# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""WaterMAE (entry 23 §23.5; lead ruling L2): a DESCRIPTIVE science test of the colour-preserving unlabelled-data
signature.

    python -B scripts/train/lite_r3dec_wmae.py corpus                      # CPU + network: corpus, held-out set
    G="python -m sentinel.core.gpu --min-free-mb 8000"
    SENTINEL_GPUS=9 $G --name r3dec_wmae_pt1 -- python -B scripts/train/lite_r3dec_wmae.py pretrain --chunk 1
    SENTINEL_GPUS=9 $G --name r3dec_wmae_pt2 -- python -B scripts/train/lite_r3dec_wmae.py pretrain --chunk 2
    SENTINEL_GPUS=9 $G --name r3dec_wmae_s0  -- python -B scripts/train/lite_r3dec_wmae.py fit --seeds 0  # 0, 1, 2
    SENTINEL_GPUS=9 $G --name r3dec_wmae_ev  -- python -B scripts/train/lite_r3dec_wmae.py eval

**Gates.**
- After chunk 1, held-out masked MSE ≤ 0.8 × the per-chip mean-colour predictor. Otherwise the run stops, and
  ``GATE_FAILED`` is written and registered.
- After fine-tuning: lower per-seed mean than ``r3dec_cf`` on at least 2 of 3 targets on national validation.
  Otherwise the arm is reported and not carried to the look.

**Rules.**
- Every row carries ``extra.pre_review = true`` and the code-pin sha256 (P3-1).
- Rows go to ``lite_r3dec/*`` experiments only.
- No TF25 row and no WQP row is read.
"""

from __future__ import annotations

import argparse
import json
import signal
import time

from sentinel.models.lite import runner as R

R.cpu_threads(4)                               # lead CPU rule of 2026-12-07 (pin 04): 4 threads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.litev2 import anchor_store as AS  # noqa: E402
from sentinel.models.litev2 import fit as FT  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import labels2b as L  # noqa: E402
from sentinel.models.litev2 import launch as LA  # noqa: E402
from sentinel.models.litev2 import nets as NN  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402
from sentinel.models.litev2 import tabular as T  # noqa: E402
from sentinel.models.litev2 import wmae as W  # noqa: E402

ARM = "r3dec_wmae_cf"
FT_DIR = paths.run_dir("lite", ARM)
NOTES = ("SENTINEL-Lite project Round 3 (entry 23), DESCRIPTIVE science test (ruling L1/L2): WaterMAE colour-"
         "preserving masked pretraining on unlabelled NAIP water chips, then the context_free recipe. Pre-review.")


def budget(hours):
    def stop(*_):
        raise TimeoutError(f"job budget of {hours} h reached")
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(int(hours * 3600))


def require_one_gpu():
    import os
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not v or "," in v:
        raise SystemExit("run through the lock helper: CUDA_VISIBLE_DEVICES must name one GPU")


def train_cache_path():
    import hashlib
    tr = RW.train_rows()
    sub = tr.loc[tr["track"] == "national", "naip_chip_id"].astype(str)
    return paths.run_dir("lite", "cache") / f"v2train_{hashlib.sha256('|'.join(sub).encode()).hexdigest()[:12]}.npy"


# --------------------------------------------------------------------------- corpus
def stage_corpus(_a, pin, pin_sha):
    from sentinel.data import chips as C
    from sentinel.data import naip as N
    from sentinel.models.litev2 import tf25 as TF
    from sentinel.models.litev2.p2_index import water_eligibility

    rd = W.run_dir()
    if (rd / "corpus_manifest.json").exists():
        raise SystemExit("the WaterMAE corpus exists; it is built once")
    with R.training_run("lite_r3dec/wmae_corpus", {"code_pin_sha256": pin_sha, "excl_km": W.EXCL_KM,
                                                   "n_new_max": W.N_NEW_MAX}, rd) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        excl = W.exclusion_points()
        man = {"exclusion_points": int(len(excl))}
        # (a) existing SSL store, spatially filtered
        sroot = paths.processed("naip_chips") / "ssl"
        idx = C.consolidate(sroot)
        idx = idx[idx["status"] == "ok"].reset_index(drop=True)
        keep, kinfo = W.keep_mask(idx["lat"], idx["lon"], excl)
        man["ssl_store"] = kinfo
        idx = idx[keep].reset_index(drop=True)
        f_ssl = rd / "corpus_ssl.npy"
        arr = np.lib.format.open_memmap(f_ssl, mode="w+", dtype=np.uint8, shape=(len(idx), 4, W.SIZE, W.SIZE))
        st = C.ChipStore(sroot)
        for i, cid in enumerate(idx["chip_id"].astype(str)):
            arr[i] = st.load(cid)
        st.close()
        arr.flush()
        del arr
        idx[["chip_id", "lat", "lon", "gsd_m", "naip_item_id"]].to_parquet(rd / "corpus_ssl_index.parquet", index=False)
        log(f"SSL store: {kinfo}")
        # (c) new 2024-25 chips at national-2b training-site locations
        lab = pd.read_parquet(paths.processed("lite_labels") / "labels_national2b.parquet",
                              columns=["naip_chip_id", "site_id", "lat", "lon"])
        role = json.loads((paths.REPO_ROOT / "docs/preregistration/lite_split_national2b.json").read_text())["chip_role"]
        lab["role"] = lab["naip_chip_id"].astype(str).map(role)
        sites = lab[lab["role"] == "train"].drop_duplicates("site_id")[["site_id", "lat", "lon"]].reset_index(drop=True)
        cat = pd.read_parquet(TF.out_dir() / "catalogue_light.parquet")
        G = 0.05
        grid: dict = {}
        for i, r in enumerate(cat.itertuples()):
            for gx in range(int(np.floor(r.xmin / G)), int(np.floor(r.xmax / G)) + 1):
                for gy in range(int(np.floor(r.ymin / G)), int(np.floor(r.ymax / G)) + 1):
                    grid.setdefault((gx, gy), []).append(i)
        pick = []
        for s, la, lo in zip(sites["site_id"], sites["lat"], sites["lon"]):
            c = [i for i in grid.get((int(np.floor(lo / G)), int(np.floor(la / G))), [])
                 if cat["xmin"].iat[i] <= lo <= cat["xmax"].iat[i] and cat["ymin"].iat[i] <= la <= cat["ymax"].iat[i]]
            if c:
                pick.append((s, la, lo, min(cat["item_id"].iat[i] for i in c)))
        cand = pd.DataFrame(pick, columns=["site_id", "lat", "lon", "item_id"])
        man["train_sites"] = int(len(sites))
        man["train_sites_in_2024_25_bbox"] = int(len(cand))
        k2, kinfo2 = W.keep_mask(cand["lat"], cand["lon"], excl)
        man["new_2024_25_filter"] = kinfo2
        cand = cand[k2].copy()
        cand["u"] = cand["site_id"].map(W.u)
        cand = cand.sort_values("u").head(W.N_NEW_MAX).reset_index(drop=True)
        items = W.full_items_cached(sorted(cand["item_id"].unique()), rd / "items_2425.jsonl", log)
        icat = pd.DataFrame([{"item_id": i, "date": it["properties"]["datetime"][:10],
                              "year": int(it["properties"].get("naip:year", 0)), "gsd": it["properties"].get("gsd"),
                              "geometry": json.dumps(it["geometry"])} for i, it in items.items()])
        si = N.sites_in_items(cand.assign(point_key=cand["site_id"]), icat)
        ok = set(zip(si["point_key"], si["item_id"]))
        cand = cand[[(a, b) in ok for a, b in zip(cand["site_id"], cand["item_id"])]].reset_index(drop=True)
        cand["request_key"] = cand["site_id"].astype(str) + "|" + cand["item_id"].astype(str)
        man["new_2024_25_requests"] = int(len(cand))
        man["new_2024_25_extract"] = W.extract_plain(cand, items, workers=4, log=log)
        nidx = C.consolidate(W.store_new())
        nidx = nidx[nidx["status"] == "ok"].reset_index(drop=True)
        st = C.ChipStore(W.store_new())
        chips = np.stack([st.load(c) for c in nidx["chip_id"]]) if len(nidx) else np.zeros((0, 4, 256, 256), np.uint8)
        st.close()
        el = water_eligibility(chips, nidx["gsd_m"].to_numpy(float)) if len(nidx) else pd.DataFrame({"eligible": []})
        chips = chips[el["eligible"].to_numpy(bool)]
        f_new = rd / "corpus_2425.npy"
        np.save(f_new, chips)
        man["new_2024_25_eligible_chips"] = int(len(chips))
        # (b) national-2b training chips (existing cache) and the held-out gate set
        f_tr = train_cache_path()
        if not f_tr.is_file():
            raise SystemExit(f"missing training chip cache {f_tr}")
        n_ssl = len(idx)
        held = np.argsort(idx["chip_id"].astype(str).map(W.u).to_numpy())[:W.N_HELDOUT]
        (rd / "heldout_idx.json").write_text(json.dumps(sorted(int(i) for i in held)))
        man.update({"corpus_ssl": {"file": str(f_ssl), "n": n_ssl, "sha256": W.sha256_file(f_ssl)},
                    "corpus_2425": {"file": str(f_new), "n": int(len(chips)), "sha256": W.sha256_file(f_new)},
                    "corpus_train": {"file": str(f_tr), "sha256": W.sha256_file(f_tr)},
                    "heldout": {"from": "corpus_ssl", "n": int(len(held)), "rule": "smallest salted-hash u(chip_id)",
                                "sha256": W.sha256_file(rd / "heldout_idx.json")}})
        (rd / "corpus_manifest.json").write_text(json.dumps(man, indent=1, default=str))
        row = log_result(workstream=X.WS, experiment="lite_r3dec/wmae_corpus", model="wmae_corpus",
                         metric="n_pretraining_chips", value=float(n_ssl - len(held) + len(chips)), split="train",
                         artifacts=[str(rd / "corpus_manifest.json")], notes=NOTES,
                         extra={**X.pre_review_extra(pin, pin_sha), "manifest": man})
        log(f"corpus done; registry row {row['id']}: {json.dumps(man, default=str)[:600]}")


def corpus() -> W.Corpus:
    rd = W.run_dir()
    held = np.array(json.loads((rd / "heldout_idx.json").read_text()), int)
    return W.Corpus({"ssl": rd / "corpus_ssl.npy", "train": train_cache_path(), "new2425": rd / "corpus_2425.npy"},
                    exclude={"ssl": held})


def leader0() -> dict:
    return torch.load(LA.init_checkpoint(True, 0), map_location="cpu", weights_only=True)["state_dict"]


# --------------------------------------------------------------------------- pretraining and gate
def stage_pretrain(a, pin, pin_sha):
    require_one_gpu()
    budget(W.CHUNK_H + 0.4)
    rd = W.run_dir()
    if (rd / "GATE_FAILED").exists():
        raise SystemExit("the WaterMAE gate failed; nothing more is run")
    with R.training_run(f"lite_r3dec/wmae_pretrain_chunk{a.chunk}", {"chunk": a.chunk, "code_pin_sha256": pin_sha,
                        "step_cap": W.STEP_CAP, "batch": W.BATCH, "mask_ratio": W.MASK_RATIO, "patch": W.PATCH},
                        rd) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        cp = corpus()
        log(f"corpus: {len(cp)} training chips")
        res = W.pretrain_chunk(a.chunk, leader0(), cp, log=log)
        d = torch.load(rd / "pretrain_last.pt", map_location="cpu", weights_only=False)
        m = W.WaterMAE(None)
        m.load_state_dict(d["model"])
        held = np.array(json.loads((rd / "heldout_idx.json").read_text()), int)
        arr = np.load(rd / "corpus_ssl.npy", mmap_mode="r")
        hr = W.heldout_ratio(m.to("cuda"), arr[np.sort(held)])
        res["heldout"] = hr
        R.write_json(rd / f"pretrain_chunk{a.chunk}.json", res)
        row = log_result(workstream=X.WS, experiment="lite_r3dec/wmae_pretrain", model=f"wmae_chunk{a.chunk}",
                         metric="heldout_masked_mse_ratio_to_mean_colour", value=float(hr["ratio"]),
                         split="train (held-out unlabelled chips)", n=int(hr["n"]),
                         artifacts=[str(rd / "pretrain_last.pt")], notes=NOTES,
                         extra={**X.pre_review_extra(pin, pin_sha), **res})
        log(f"chunk {a.chunk}: step {res['step']}, held-out ratio {hr['ratio']:.4f} (gate {W.GATE_RATIO}); row {row['id']}")
        if a.chunk == 1 and not hr["gate_pass"]:
            (rd / "GATE_FAILED").write_text(json.dumps(hr))
            raise SystemExit("WaterMAE gate failed after chunk 1: stop (entry 23 §23.5)")
        if a.chunk == 2:
            torch.save({"student": m.student.state_dict(), "step": res["step"],
                        "source": "pretrain_last.pt after chunk 2"}, rd / "wmae_student.pt")


# --------------------------------------------------------------------------- fine-tune and eval (context_free recipe)
def cfg_wmae() -> dict:
    cfg = FT.arm_config("context_free")
    cfg["arm"] = ARM
    cfg["init"] = "WaterMAE self-supervised image branch (wmae_student.pt), started from the seed-0 leader"
    return cfg


def ssl_student() -> tuple[dict, str]:
    f = W.run_dir() / "wmae_student.pt"
    return torch.load(f, map_location="cpu", weights_only=False)["student"], W.sha256_file(f)


def stage_fit(a, pin, pin_sha):
    require_one_gpu()
    budget(0.75 * len(a.seeds))
    cfg = cfg_wmae()
    state, ssl_sha = ssl_student()
    todo = [s for s in a.seeds if not (FT_DIR / f"model_seed{s}.pt").exists()]
    with R.training_run("lite_r3dec/wmae_fit", {**cfg, "seeds": todo, "code_pin_sha256": pin_sha}, FT_DIR) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        chips = RW.chips(tr, cache_name="v2train")
        anchors = AS.load_table("train", tr["uid"])[list(L.TARGETS)].reset_index(drop=True)
        tens = FT.build_tensors(tr, chips, ftr["sc"], anchors, cfg["targets"], reduced=False, with_set=False)
        for s in todo:
            t0 = time.time()
            model, hist, info = FT.train(cfg, tens, seed=s, device="cuda", leader_state=state,
                                         log=lambda m, s=s: log(f"seed {s} {m}"))
            ck = FT_DIR / f"model_seed{s}.pt"
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "seed": s, "hist": hist, "info": info,
                        "ssl_student_sha256": ssl_sha, "code_pin_sha256": pin_sha}, ck)
            row = log_result(workstream=X.WS, experiment="lite_r3dec/fit", model=ARM, metric="train_loss_final",
                             value=float(hist[-1]["loss"]), split="train", n=int(len(tr)),
                             config=R.public_config(cfg), artifacts=[str(ck)], notes=NOTES,
                             extra={**X.pre_review_extra(pin, pin_sha), "seed": s, "ssl_student_sha256": ssl_sha,
                                    "seconds": round(time.time() - t0, 1), "loss_events": info.get("loss_events", []),
                                    "n_parameters": NN.count_parameters(model), "checkpoint_sha256": X.sha256_file(ck)})
            log(f"seed {s} done in {time.time() - t0:.0f} s; row {row['id']}")
            del model
            torch.cuda.empty_cache()


@torch.no_grad()
def embed(state: dict, tens: FT.Tensors, batch: int = 64) -> np.ndarray:
    """Centre-window-pooled decoder output (48) of the self-supervised image branch (as S11's embedding)."""
    m = W.WaterMAE(None)
    m.student.load_state_dict(state, strict=True)
    m = m.to("cuda").eval()
    out = []
    for i in range(0, tens.n, batch):
        dn = tens.dn[i:i + batch].to("cuda").float()
        top = m.features(m.normalise(dn)).float()
        out.append((top * tens.pool_w[i:i + batch].to("cuda").unsqueeze(1)).sum((2, 3)).cpu().numpy())
    return np.concatenate(out)


def _log(block, name, scores, extra, experiment, artifacts):
    ids = []
    for t, sc in scores.items():
        if not np.isfinite(sc.get("value", np.nan)):
            continue
        sec = {k: v for k, v in sc.items() if k not in ("value", "ci_low", "ci_high")}
        ids.append(log_result(workstream=X.WS, experiment=experiment, model=name, metric=sc["primary"],
                              value=sc["value"], split="val", n=sc["n"], ci_low=sc["ci_low"], ci_high=sc["ci_high"],
                              ci_method=f"cluster bootstrap over water bodies (B=2000, {sc['n_groups']} groups)",
                              target=t, artifacts=[str(x) for x in artifacts], notes=NOTES,
                              extra={"secondary": sec, "block": block, "label_version": L.VERSION, **extra})["id"])
    return ids


def stage_eval(a, pin, pin_sha):
    require_one_gpu()
    budget(0.75)
    cfg = cfg_wmae()
    state, ssl_sha = ssl_student()
    cks = [FT_DIR / f"model_seed{s}.pt" for s in (0, 1, 2)]
    if [c for c in cks if not c.is_file()] or (FT_DIR / "summary.json").exists():
        raise SystemExit("needs three seeds and no earlier evaluation")
    from sentinel.models.lite import baselines as B
    B.GBM_PARAMS["n_jobs"] = 4        # in-process: every NEW fit at 4 threads (lead rule 2026-12-07/08); frozen value 6
    with R.training_run("lite_r3dec/wmae_eval", {**cfg, "code_pin_sha256": pin_sha}, FT_DIR) as run:
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        ttens = FT.build_tensors(tr, RW.chips(tr, cache_name="v2train"), ftr["sc"],
                                 AS.load_table("train", tr["uid"])[list(L.TARGETS)].reset_index(drop=True),
                                 cfg["targets"], reduced=False, with_set=False)
        Etr = embed(state, ttens)
        summary = {"arm": ARM, "ssl_student_sha256": ssl_sha, "code_pin_sha256": pin_sha, "blocks": {}}
        for b in RW.EVAL_BLOCKS:
            ev = RW.eval_rows(b)
            fev = H.feature_store(ev, b, None)
            anchors = AS.load_table(b, ev["uid"])[list(L.TARGETS)].reset_index(drop=True)
            tens = FT.build_tensors(ev, RW.chips(ev, cache_name="v2val" if b == "national_val" else None), fev["sc"],
                                    anchors[list(cfg["targets"])], cfg["targets"], reduced=False, with_set=False)
            mus, sds, per_seed = [], [], {}
            for s, ck in zip((0, 1, 2), cks):
                d = torch.load(ck, map_location="cpu", weights_only=True)
                model = FT.build_model(cfg)
                model.load_state_dict(d["state_dict"], strict=True)
                p = FT.predict(model.to("cuda").eval(), {**cfg, "amp": False}, tens, device="cuda")
                mus.append(p["mu"])
                sds.append(p["sd"])
                pm, ps = FT.prediction_dict(cfg, p["mu"]), FT.prediction_dict(cfg, p["sd"])
                per_seed[s] = H.score_block(b, ev, pm, ps)
                H.save_predictions(FT_DIR / f"pred_{b}_{ARM}_seed{s}.parquet", ev, pm, ps)
                del model
            mu, sd = FT.ensemble(mus, sds)
            preds, sig = FT.prediction_dict(cfg, mu), FT.prediction_dict(cfg, sd)
            f = FT_DIR / f"pred_{b}_{ARM}.parquet"
            H.save_predictions(f, ev, preds, sig)
            scores = H.score_block(b, ev, preds, sig)
            Eev = embed(state, tens)
            gp, _ = T.fit_predict_stacked(ftr["X"], tr[list(RW.Y_COLS)], Etr, fev["X"], Eev)
            gscores = H.score_block(b, ev, gp, None)
            ex = {**X.pre_review_extra(pin, pin_sha), "seeds": [0, 1, 2], "ssl_student_sha256": ssl_sha,
                  "per_seed": {f"seed{s}": {t: v["value"] for t, v in sc.items()} for s, sc in per_seed.items()},
                  "per_seed_mean": {t: float(np.mean([per_seed[s][t]["value"] for s in per_seed if t in per_seed[s]]))
                                    for t in scores}}
            ids = _log(b, ARM, scores, ex, X.EXPERIMENT[b], [f, *cks])
            for s, sc in per_seed.items():
                ids += _log(b, f"{ARM}_seed{s}", sc, {**X.pre_review_extra(pin, pin_sha), "seed": s},
                            X.PER_SEED_EXPERIMENT[b], [FT_DIR / f"pred_{b}_{ARM}_seed{s}.parquet"])
            ids += _log(b, "r3dec_wmae_gbm_on_ssl_embedding", gscores,
                        {**X.pre_review_extra(pin, pin_sha), "gbm_n_jobs": B.GBM_PARAMS["n_jobs"], "role": "parity control: S6 features + 16 PCs of the "
                         "self-supervised embedding (tabular.fit_predict_stacked)"}, X.EXPERIMENT[b], [f])
            summary["blocks"][b] = {"ensemble": scores, "per_seed": per_seed, "gbm_on_ssl_embedding": gscores,
                                    "registry_rows": ids}
            for t, sc in scores.items():
                run.metric(f"{b}/{t}", sc["value"])
            print(b, {t: round(v["value"], 3) for t, v in scores.items()}, "GBM-on-SSL",
                  {t: round(v["value"], 3) for t, v in gscores.items()}, flush=True)
        R.write_json(FT_DIR / "summary.json", summary)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("corpus")
    p = sp.add_parser("pretrain")
    p.add_argument("--chunk", type=int, choices=[1, 2], required=True)
    f = sp.add_parser("fit")
    f.add_argument("--seeds", type=int, nargs="+", default=[0])
    sp.add_parser("eval")
    a = ap.parse_args(argv)
    stamp.require_stamp(f"lite_r3dec wmae {a.cmd}")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    {"corpus": stage_corpus, "pretrain": stage_pretrain, "fit": stage_fit, "eval": stage_eval}[a.cmd](a, pin, pin_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
