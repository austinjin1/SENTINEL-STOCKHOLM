# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Training and prediction for the round-3 networks (`sonde_round3_amendment.md` §3.1(6–7), §4.2–§4.3, §6).

The recipe is shared by SONDE-HX, R-NH-hourly and LSTM-hourly (tuning parity: same loop, same budget):
- AdamW (lr 1e-3, weight decay 1e-5), batch 256, gradient clip 1, fp16 autocast with GradScaler.
- An epoch is 800 batches (the stamped `train_v2` recipe, `steps_per_epoch` 800, on which the §12 budget rests),
  drawn without replacement from a fresh permutation of the fit rows; ≤ 30 epochs.
- Early stopping on a fixed subsample (≤ 30,000 rows) of the early-stopping basin groups' rows; patience 4.
- **Stage 1** uses the product registered as ``"train"`` (perfect prog). **Stage 2** fine-tunes from the stage-1 best
  on ``"real"`` (real GEFS (re)forecasts; the stamped use names): lr / 3, ≤ 10 epochs, patience 3.
- **Loss:** the mean pinball loss over the 19 levels on every finite target, with per-target weights
  w_t = `task_weights[t]` × (1 for primary, 0.25 for auxiliary variables). For SONDE-HX's multi-task loss
  `task_weights` = 1 / the pooled in-fold SD of the standardised target (§3.1(6)), computed by the driver from the
  fit rows and fixed per fold before training; single-target networks use 1. Secondary daily heads: 0.25. CMAL heads
  use their NLL.
- **Padrón comparator** (`padron.py`): the same loop, rows and stages, with its own declared optimiser (Adam,
  weight decay 0), fp32, learning rate, gradient clip and schedule (P1 = the paper's, P2 = the shared one). The TFT
  uses the shared pinball loss; the RNNED is PyTorch Forecasting's `RecurrentNetwork` with its own MAE loss
  (`own_loss`, review F2).
- **Batch loading (rulings 05 S5-2):** every arm builds its batches in background threads (`loader_threads`, default
  2), in order, with the row permutation drawn in the main thread; the batches, losses and parameters are bitwise those
  of synchronous loading (tested).
- **Resume (entry-17 re-check R1):** each epoch's row permutation comes from (seed, stage, epoch), and the torch,
  CUDA, numpy and Python RNG states are saved in `last.pt` and restored, and every epoch re-arms cuDNN's LSTM
  dropout state. A fit that stops on its time budget and resumes is then bitwise the uninterrupted fit: tested on
  CPU, and checked on a GPU for every arm whose GPU kernels are deterministic. The TFT's are not: the published
  class's interpolation backward (upsample_linear1d) uses atomic adds on CUDA, so two uninterrupted TFT GPU fits
  already differ in the last bits.
- **Time:** a process checkpoints after every epoch (`last.pt` = model + optimiser + scaler + epoch + history) and
  returns ``"budget"`` when the next epoch would pass ``max_minutes``; the same call resumes.
"""

from __future__ import annotations

import json
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sentinel.models.sonde_v2.nets import CMALHead, pinball

from .hx_data import HX_VARS, PRIMARY
from .nets_hx import LSTMHourly, RNHHourly, SondeHX
from .padron import PadronRNNED, PadronTFT, n_inputs

ARMS = ("sonde_hx", "rnh_hourly", "lstm_hourly", "padron_tft", "padron_rnned", "mf_lstm_nwp")


@dataclass
class HXTrainConfig:
    arm: str
    config: str
    targets: tuple = tuple(range(len(HX_VARS)))           # indices into HX_VARS the model predicts
    seed: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch: int = 256
    clip: float = 1.0
    max_epochs: int = 30
    patience: int = 4
    es_max_samples: int = 30_000
    epoch_rows: int = 800 * 256                             # rows per epoch: 800 batches of 256 (stamped recipe)
    stage2_lr_div: float = 3.0
    stage2_max_epochs: int = 10
    stage2_patience: int = 3
    aux_weight: float = 0.25
    daily_weight: float = 0.25
    model_kw: dict = field(default_factory=dict)
    task_weights: tuple | None = None                       # per HX_VARS index (§3.1(6)); None = 1
    es_issue_rule: str | None = None                        # "paper15": Padrón et al.'s validation calendar (R2)
    micro_batch: int | None = None                          # gradient accumulation over micro-batches (memory only)
    eval_batch: int = 512                                   # rows per forward pass in early stopping and prediction
    loader_threads: int = 2                                 # background batch building (S5-2); 0 = synchronous
    optimizer: str = "adamw"                                # "adamw" | "adam" (Padrón arms: the library default)
    amp: bool = True                                        # fp16 autocast (Padrón arms: fp32, the library default)


def build_model(cfg: HXTrainConfig, sample: dict, n_huc: int) -> torch.nn.Module:
    n_dyn, n_static = sample["x_dyn"].shape[-1], sample["x_static"].shape[-1]
    nwp_fields = [x.shape[-1] for x in sample["nwp_x"]]
    n_hourly = sample["x_hourly"].shape[-1]
    if cfg.arm == "sonde_hx":
        n_primary = sum(1 for t in cfg.targets if HX_VARS[t] in PRIMARY)
        return SondeHX(n_dyn, n_static, n_huc, nwp_fields, n_hourly, len(cfg.targets), n_primary, **cfg.model_kw)
    if cfg.arm == "rnh_hourly":
        return RNHHourly(n_dyn, n_static, n_huc, nwp_fields, **cfg.model_kw)
    if cfg.arm == "lstm_hourly":
        return LSTMHourly(n_dyn, n_static, n_huc, n_hourly, nwp_fields, **cfg.model_kw)
    if cfg.arm in ("padron_tft", "padron_rnned"):
        if len(cfg.targets) != 1:
            raise ValueError("the Padrón comparator is single-target")
        cls = PadronTFT if cfg.arm == "padron_tft" else PadronRNNED
        return cls(*n_inputs(sample), n_huc, **cfg.model_kw)
    if cfg.arm == "mf_lstm_nwp":                     # Hy2DL's MF2LSTM, unchanged (mf2lstm_ref; §4.4)
        from .mf2lstm_ref import MF2LSTMRef
        if len(cfg.targets) != 1:
            raise ValueError("MF-LSTM-NWP is single-target")
        return MF2LSTMRef(sample, n_huc, **cfg.model_kw)
    raise ValueError(cfg.arm)


def to_torch(b: dict, dev, targets: tuple) -> dict:
    out = {}
    for k, v in b.items():
        if isinstance(v, list):
            out[k] = [torch.as_tensor(np.asarray(x)).to(dev) for x in v]
        elif isinstance(v, np.ndarray):
            t = torch.as_tensor(v)
            out[k] = t.to(dev).float() if t.dtype in (torch.float16, torch.float64) else t.to(dev)
    sel = list(targets)
    for k in ("yh", "ah", "yh_path"):
        if k in out:
            out[k] = out[k][..., sel]
    if "yd" in out:                       # daily targets: the [mean, min, max] columns of the model's primaries
        cols = [3 * PRIMARY.index(HX_VARS[t]) + c for t in sel if HX_VARS[t] in PRIMARY for c in range(3)]
        out["yd"] = out["yd"][..., cols]
    return out


def _weights(cfg: HXTrainConfig, dev) -> torch.Tensor:
    tw = cfg.task_weights
    return torch.tensor([(1.0 if HX_VARS[t] in PRIMARY else cfg.aux_weight) * (1.0 if tw is None else float(tw[t]))
                         for t in cfg.targets], device=dev)


def term_dens(model, bt: dict, cfg: HXTrainConfig) -> list[float]:
    """The denominators of the masked means that make up an arm's loss, from the batch alone (no forward pass), in
    the order of `loss_terms`: an own loss → its count of finite targets (`own_loss_weight`); a CMAL head → the count
    of finite targets; the shared pinball → Σ over finite targets of their weights, plus the count of finite daily
    targets when the model has daily heads (SONDE-HX)."""
    y = bt["yh"]
    if hasattr(model, "own_loss"):
        return [float(model.own_loss_weight(bt))]
    if getattr(model, "head_kind", None) == "cmal":
        return [float(torch.isfinite(y).sum())]
    w = _weights(cfg, y.device)[None, None, :].expand_as(y)
    dens = [float((torch.isfinite(y) * w).sum())]
    if getattr(model, "daily", None) is not None and cfg.daily_weight > 0:
        dens.append(float(torch.isfinite(bt["yd"]).sum()))
    return dens


def loss_terms(model, out: dict, bt: dict, cfg: HXTrainConfig) -> list[tuple[torch.Tensor, float]]:
    """[(masked-mean loss term, coefficient)], in the order of `term_dens`; the loss is Σ coefficient × term."""
    y = bt["yh"]
    if hasattr(model, "own_loss"):                   # a reference run from published code keeps its own loss
        return [(model.own_loss(out, bt), 1.0)]
    if "qh_par" in out:
        return [(CMALHead.nll(out["qh_par"], y), 1.0)]
    w = _weights(cfg, y.device)[None, None, :].expand_as(y)
    terms = [(pinball(out["qh"], y, weights=w), 1.0)]
    if "qd" in out and cfg.daily_weight > 0:
        terms.append((pinball(out["qd"], bt["yd"]), cfg.daily_weight))
    return terms


def loss_fn(model, out: dict, bt: dict, cfg: HXTrainConfig) -> torch.Tensor:
    return sum(c * term for term, c in loss_terms(model, out, bt, cfg))


def prefetch(fn, jobs, threads: int, depth: int | None = None):
    """Yield ``fn(job)`` for each job IN ORDER, building up to ``depth`` results ahead in ``threads`` background
    threads (rulings 05 S5-2). ``jobs`` is consumed in the calling thread, so any random draw it makes (the epoch's
    row permutation) happens in the same order as without prefetching. ``threads = 0`` is synchronous. The functions
    passed here build numpy batches only: no random draw and no model call happens in a background thread."""
    if threads <= 0:
        for j in jobs:
            yield fn(j)
        return
    depth = depth or 2 * threads
    it = iter(jobs)
    with ThreadPoolExecutor(max_workers=threads) as ex:
        q = deque(ex.submit(fn, j) for j in islice(it, depth))
        while q:
            fut = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append(ex.submit(fn, nxt))
            yield fut.result()


def rng_state(device) -> dict:
    """R1: the process's random streams at the end of an epoch: torch (CPU), the fit's CUDA device, numpy's global
    stream and Python's. Saved in last.pt as tensors, lists and numbers, which torch.load(weights_only=True) reads."""
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    st = {"torch": torch.get_rng_state(),
          "numpy": [kind, torch.as_tensor(keys.astype(np.int64)), int(pos), int(has_gauss), float(cached)],
          "python": [list(x) if isinstance(x, tuple) else x for x in random.getstate()]}
    if str(device).startswith("cuda"):
        st["cuda"] = torch.cuda.get_rng_state(device)
    return st


def set_rng_state(st: dict, device) -> None:
    """R1: restore the streams saved by `rng_state`. last.pt is loaded with map_location=device, so a GPU fit's
    saved states arrive as CUDA tensors; the setters take CPU tensors."""
    torch.set_rng_state(st["torch"].cpu())
    kind, keys, pos, has_gauss, cached = st["numpy"]
    np.random.set_state((kind, keys.cpu().numpy().astype(np.uint32), int(pos), int(has_gauss), float(cached)))
    py = st["python"]
    random.setstate((int(py[0]), tuple(int(v) for v in py[1]), py[2]))
    if "cuda" in st and str(device).startswith("cuda"):
        torch.cuda.set_rng_state(st["cuda"].cpu(), device)


def rearm_cudnn_dropout(device) -> None:
    """R1, GPU: cuDNN's LSTM dropout (between stacked layers; the TFT's 2-layer LSTM) keeps its own random state,
    which torch.cuda.get_rng_state does not hold. cuDNN re-initialises that state from the CUDA generator at its first
    training call after the generator's state has been set. Setting the generator to its own state at the start of
    every epoch (the stream is unchanged) makes that re-initialisation happen at the same points in an uninterrupted
    fit as in a resumed one (torch 2.7.1; checked on a GPU by scripts/train/sonde_r3_r1_gpu_check.py)."""
    if str(device).startswith("cuda"):
        torch.cuda.set_rng_state(torch.cuda.get_rng_state(device), device)


def epoch_rng(seed: int, stage: int, epoch: int) -> np.random.Generator:
    """R1: the row-permutation generator of one epoch, a function of (seed, stage, epoch) only. A checkpoint is
    written only at an epoch's end, so this generator never needs saving."""
    return np.random.default_rng([int(seed), int(stage), int(epoch)])


def _batches(n: int, bs: int, rng: np.random.Generator, limit: int | None):
    idx = rng.permutation(n)
    if limit is not None:
        idx = idx[:limit]
    for a in range(0, idx.size, bs):
        yield idx[a:a + bs]


def paper15(dates) -> np.ndarray:
    """Padrón et al. 2025's validation calendar (R2, rulings 02 S2-3): forecasts issued every 15 days from 4 January
    to 30 November of each year (23 per year), as their 2021 validation set. Boolean mask over issue dates."""
    d = pd.DatetimeIndex(dates)
    start = pd.to_datetime(pd.DataFrame({"year": d.year, "month": 1, "day": 4}))
    off = (d - pd.DatetimeIndex(start)).days.to_numpy()
    end = pd.DatetimeIndex(pd.to_datetime(pd.DataFrame({"year": d.year, "month": 11, "day": 30})))
    return (off >= 0) & (off % 15 == 0) & (d <= end)


WY2023 = (pd.Timestamp("2022-10-01"), pd.Timestamp("2023-09-30"))


def paper15_wy2023(dates) -> np.ndarray:
    """Rulings 04 S4-1 (the Padrón arms): ONE validation year, WY2023, on the paper's calendar, i.e. the 23 issue dates
    4 Jan + 15 k (to 30 Nov) that fall in 1 Oct 2022 … 30 Sep 2023 (5 in Oct-Nov 2022, 18 in Jan-Sep 2023). The
    paper validated on one year (23 forecasts in 2021)."""
    d = pd.DatetimeIndex(dates)
    return paper15(d) & (d >= WY2023[0]) & (d <= WY2023[1])


ES_RULES = {"paper15": paper15, "paper15_wy2023": paper15_wy2023}


def evaluate_loss(model, hxt, si, ti, cfg, use, dev, bs: int | None = None) -> float:
    bs = bs or cfg.eval_batch
    model.eval()
    num, den, coef = None, None, None
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                         enabled=cfg.amp and str(dev).startswith("cuda")):
        chunks = prefetch(lambda a: hxt.batch(si[a:a + bs], ti[a:a + bs], use), range(0, si.size, bs),
                          cfg.loader_threads)
        for b in chunks:
            bt = to_torch(b, dev, cfg.targets)
            terms, dens = loss_terms(model, model(bt), bt, cfg), term_dens(model, bt, cfg)
            if num is None:
                num, den, coef = [0.0] * len(terms), [0.0] * len(terms), [c for _, c in terms]
            for k, ((t, _), d) in enumerate(zip(terms, dens)):
                num[k] += float(t) * d
                den[k] += d
    model.train()
    # every arm: Σ_k coefficient_k × (exact masked mean of term k over all rows), whatever the inference batch
    return float(sum(c * (nk / dk if dk > 0 else 0.0) for nk, dk, c in zip(num or [], den or [], coef or [])))


def es_rows(cfg: HXTrainConfig, hxt, es: tuple) -> tuple[np.ndarray, np.ndarray]:
    """The early-stopping rows an arm uses: the paper's calendar (Padrón, R2), or a seeded cap, or all."""
    esi, eti = es
    if cfg.es_issue_rule is not None:                  # a calendar rule (Padrón: S4-1): all rows on it, no cap
        if cfg.es_issue_rule not in ES_RULES:
            raise ValueError(cfg.es_issue_rule)
        keep = ES_RULES[cfg.es_issue_rule](hxt.dates[eti])
        return esi[keep], eti[keep]
    if cfg.es_max_samples is not None and esi.size > cfg.es_max_samples:
        sel = np.random.default_rng(cfg.seed).choice(esi.size, cfg.es_max_samples, replace=False)
        return esi[sel], eti[sel]
    return esi, eti


def accumulate(model, nps: list, cfg: HXTrainConfig, device, scaler, amp: bool) -> torch.Tensor:
    """Forward and backward over the micro-batches ``nps`` (numpy batch dicts) of one optimiser step, for every arm.
    Term k of micro-batch i is weighted by den_k,i / Σ_i den_k,i (`term_dens`), so the summed gradient equals that of
    the full batch's loss Σ_k coef_k × (masked mean of term k) (entry-11 L1, generalised in entry 15). Returns the
    step's loss (detached)."""
    bts = [to_torch(b, device, cfg.targets) for b in nps]
    dens = [term_dens(model, bt, cfg) for bt in bts]
    tot = [sum(d[k] for d in dens) for k in range(len(dens[0]))]
    loss = torch.zeros((), device=device)
    for bt, d in zip(bts, dens):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            terms = loss_terms(model, model(bt), bt, cfg)
            li = sum(c * t * (dk / tk if tk > 0 else 0.0) for (t, c), dk, tk in zip(terms, d, tot))
        scaler.scale(li).backward()
        loss = loss + li.detach()
    return loss


def select_stage(cfg: HXTrainConfig, hxt, es: tuple, ckpts: dict, *, use: str = "real", device: str = "cuda",
                 log=print) -> dict:
    """Rulings 03 S3-2 (the Padrón arms only): score each stage's best checkpoint on the arm's OWN early-stopping rows
    with the real GEFS forecasts (``use="real"``) and keep the better (lower loss; stage 1 on a tie)."""
    esi, eti = es_rows(cfg, hxt, es)
    model = build_model(cfg, hxt.batch(esi[:2], eti[:2], use), hxt.ten.st.n_huc).to(device)
    losses = {}
    for name, path in ckpts.items():
        model.load_state_dict(torch.load(path, map_location=device))
        losses[name] = float(evaluate_loss(model, hxt, esi, eti, cfg, use, device))
    chosen = min(losses, key=lambda k: (losses[k], list(ckpts).index(k)))
    log(f"[S3-2] early-stopping loss on {use}: {losses} -> {chosen}")
    return {"losses": losses, "chosen": chosen, "path": str(ckpts[chosen]), "n_es_rows": int(esi.size), "use": use}


def train(cfg: HXTrainConfig, hxt, fit: tuple, es: tuple, ckpt: Path, *, use: str, device: str = "cuda",
          max_minutes: float = 95.0, stage: int = 1, init_from: Path | None = None, log=print) -> dict:
    """Train one stage; returns {"status": "done" | "budget", ...}. Resumes from ``ckpt/last.pt`` if present."""
    t0 = time.time()
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed + 1000 * stage)
    fsi, fti = fit
    esi, eti = es_rows(cfg, hxt, es)
    model = build_model(cfg, hxt.batch(fsi[:2], fti[:2], use), hxt.ten.st.n_huc).to(device)
    lr = cfg.lr / (cfg.stage2_lr_div if stage == 2 else 1.0)
    opt = (torch.optim.Adam if cfg.optimizer == "adam" else torch.optim.AdamW)(model.parameters(), lr=lr,
                                                                              weight_decay=cfg.weight_decay)
    amp = cfg.amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    max_ep = cfg.stage2_max_epochs if stage == 2 else cfg.max_epochs
    patience = cfg.stage2_patience if stage == 2 else cfg.patience
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "history": []}
    if (ckpt / "last.pt").exists():
        sd = torch.load(ckpt / "last.pt", map_location=device)
        model.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"]); scaler.load_state_dict(sd["scaler"])
        state = sd["state"]
        if "rng" in sd:                              # R1: every random stream continues where it stopped
            set_rng_state(sd["rng"], device)
    elif init_from is not None:
        model.load_state_dict(torch.load(init_from, map_location=device))
    if (ckpt / "DONE").exists():
        return {"status": "done", **json.loads((ckpt / "DONE").read_text())}
    ep_minutes = max([h["minutes"] for h in state["history"]], default=0.0)
    while state["epoch"] < max_ep and state["bad"] < patience:
        if (time.time() - t0) / 60 + 1.2 * ep_minutes > max_minutes:
            log(f"[train] budget: {state['epoch']} epochs done; resume with the same call")
            return {"status": "budget", **state}
        te = time.time()
        model.train()
        tot, n = 0.0, 0
        def build(idx):
            mb = cfg.micro_batch or idx.size
            return idx, [hxt.batch(fsi[idx[c:c + mb]], fti[idx[c:c + mb]], use) for c in range(0, idx.size, mb)]
        rng = epoch_rng(cfg.seed, stage, state["epoch"])                  # R1: (seed, stage, epoch)
        rearm_cudnn_dropout(device)                                       # R1, GPU: cuDNN's own dropout state
        for idx, nps in prefetch(build, _batches(fsi.size, cfg.batch, rng, cfg.epoch_rows), cfg.loader_threads):
            opt.zero_grad(set_to_none=True)
            loss = accumulate(model, nps, cfg, device, scaler, amp)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            tot += float(loss) * idx.size
            n += idx.size
        es_loss = evaluate_loss(model, hxt, esi, eti, cfg, use, device)
        state["epoch"] += 1
        minutes = (time.time() - te) / 60
        ep_minutes = max(ep_minutes, minutes)
        state["history"].append({"epoch": state["epoch"], "train": tot / max(n, 1), "es": es_loss, "minutes": minutes})
        if es_loss < state["best"]:
            state["best"], state["bad"] = es_loss, 0
            torch.save(model.state_dict(), ckpt / "best.pt")
        else:
            state["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "state": state, "rng": rng_state(device)}, ckpt / "last.pt")
        log(f"[train] stage {stage} epoch {state['epoch']}: train {tot / max(n, 1):.4f} es {es_loss:.4f} "
            f"({minutes:.1f} min)")
    done = {"epochs": state["epoch"], "best": state["best"], "history": state["history"], "config": asdict(cfg),
            "stage": stage, "use": use, "n_fit_rows": int(fsi.size), "n_es_rows": int(esi.size)}
    (ckpt / "DONE").write_text(json.dumps(done, indent=1, default=str))
    return {"status": "done", **done}


def predict(cfg: HXTrainConfig, hxt, ckpt: Path, si: np.ndarray, ti: np.ndarray, *, use: str, device: str = "cuda",
            bs: int | None = None) -> dict:
    """Standardised quantiles: qh (n, 5, V, 19); qd (n, 7, 9, 19) when the model has daily heads. A point-only model
    (`model.point_only`, the Padrón RNNED: rulings 02 S2-2) returns ``point`` (n, 5, V) and no quantiles."""
    bs = bs or cfg.eval_batch
    model = build_model(cfg, hxt.batch(si[:2], ti[:2], use), hxt.ten.st.n_huc).to(device)
    model.load_state_dict(torch.load(ckpt / "best.pt", map_location=device))
    model.eval()
    qh, qd, pt = [], [], []
    point_only = bool(getattr(model, "point_only", False))
    with torch.no_grad():
        chunks = prefetch(lambda a: hxt.batch(si[a:a + bs], ti[a:a + bs], use), range(0, si.size, bs),
                          cfg.loader_threads)
        for b in chunks:
            bt = to_torch(b, device, cfg.targets)
            out = model(bt)
            if point_only:
                pt.append(model.own_point(out).float().cpu().numpy())
                continue
            if hasattr(model, "own_quantiles"):      # (n, 5, V, 19) from the reference's own output
                q = model.own_quantiles(out)
            else:
                q = CMALHead.quantiles(out["qh_par"]) if "qh_par" in out else out["qh"]
            qh.append(q.float().cpu().numpy())
            if "qd" in out:
                qd.append(out["qd"].float().cpu().numpy())
    if point_only:
        return {"point": np.concatenate(pt) if pt else np.zeros((0, 5, len(cfg.targets)), np.float32)}
    res = {"qh": np.concatenate(qh) if qh else np.zeros((0, 5, len(cfg.targets), 19), np.float32)}
    if qd:
        res["qd"] = np.concatenate(qd)
    return res
