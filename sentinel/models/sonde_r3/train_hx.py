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
- **Time:** a process checkpoints after every epoch (`last.pt` = model + optimiser + scaler + epoch + history) and
  returns ``"budget"`` when the next epoch would pass ``max_minutes``; the same call resumes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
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


def loss_fn(model, out: dict, bt: dict, cfg: HXTrainConfig) -> torch.Tensor:
    y = bt["yh"]                                                             # (B, 5, V)
    if hasattr(model, "own_loss"):                   # a reference run from published code keeps its own loss
        return model.own_loss(out, bt)
    if "qh_par" in out:
        loss = CMALHead.nll(out["qh_par"], y)
    else:
        w = _weights(cfg, y.device)[None, None, :].expand_as(y)
        loss = pinball(out["qh"], y, weights=w)
    if "qd" in out and cfg.daily_weight > 0:
        loss = loss + cfg.daily_weight * pinball(out["qd"], bt["yd"])
    return loss


def _batches(n: int, bs: int, rng: np.random.Generator, limit: int | None):
    idx = rng.permutation(n)
    if limit is not None:
        idx = idx[:limit]
    for a in range(0, idx.size, bs):
        yield idx[a:a + bs]


def evaluate_loss(model, hxt, si, ti, cfg, use, dev, bs: int = 512) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                         enabled=cfg.amp and str(dev).startswith("cuda")):
        for a in range(0, si.size, bs):
            bt = to_torch(hxt.batch(si[a:a + bs], ti[a:a + bs], use), dev, cfg.targets)
            tot += float(loss_fn(model, model(bt), bt, cfg)) * min(bs, si.size - a)
            n += min(bs, si.size - a)
    model.train()
    return tot / max(n, 1)


def train(cfg: HXTrainConfig, hxt, fit: tuple, es: tuple, ckpt: Path, *, use: str, device: str = "cuda",
          max_minutes: float = 95.0, stage: int = 1, init_from: Path | None = None, log=print) -> dict:
    """Train one stage; returns {"status": "done" | "budget", ...}. Resumes from ``ckpt/last.pt`` if present."""
    t0 = time.time()
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed + 1000 * stage)
    rng = np.random.default_rng(cfg.seed + 1000 * stage)
    fsi, fti = fit
    esi, eti = es
    if esi.size > cfg.es_max_samples:
        sel = np.random.default_rng(cfg.seed).choice(esi.size, cfg.es_max_samples, replace=False)
        esi, eti = esi[sel], eti[sel]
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
        rng = np.random.default_rng(cfg.seed + 1000 * stage + state["epoch"])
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
        for idx in _batches(fsi.size, cfg.batch, rng, cfg.epoch_rows):
            bt = to_torch(hxt.batch(fsi[idx], fti[idx], use), device, cfg.targets)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = loss_fn(model, model(bt), bt, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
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
                    "state": state}, ckpt / "last.pt")
        log(f"[train] stage {stage} epoch {state['epoch']}: train {tot / max(n, 1):.4f} es {es_loss:.4f} "
            f"({minutes:.1f} min)")
    done = {"epochs": state["epoch"], "best": state["best"], "history": state["history"], "config": asdict(cfg),
            "stage": stage, "use": use, "n_fit_rows": int(fsi.size), "n_es_rows": int(esi.size)}
    (ckpt / "DONE").write_text(json.dumps(done, indent=1, default=str))
    return {"status": "done", **done}


def predict(cfg: HXTrainConfig, hxt, ckpt: Path, si: np.ndarray, ti: np.ndarray, *, use: str, device: str = "cuda",
            bs: int = 512) -> dict:
    """Standardised quantiles: qh (n, 5, V, 19); qd (n, 7, 9, 19) when the model has daily heads."""
    model = build_model(cfg, hxt.batch(si[:2], ti[:2], use), hxt.ten.st.n_huc).to(device)
    model.load_state_dict(torch.load(ckpt / "best.pt", map_location=device))
    model.eval()
    qh, qd = [], []
    with torch.no_grad():
        for a in range(0, si.size, bs):
            bt = to_torch(hxt.batch(si[a:a + bs], ti[a:a + bs], use), device, cfg.targets)
            out = model(bt)
            if hasattr(model, "own_quantiles"):      # (n, 5, V, 19) from the reference's own output
                q = model.own_quantiles(out)
            else:
                q = CMALHead.quantiles(out["qh_par"]) if "qh_par" in out else out["qh"]
            qh.append(q.float().cpu().numpy())
            if "qd" in out:
                qd.append(out["qd"].float().cpu().numpy())
    res = {"qh": np.concatenate(qh) if qh else np.zeros((0, 5, len(cfg.targets), 19), np.float32)}
    if qd:
        res["qd"] = np.concatenate(qd)
    return res
