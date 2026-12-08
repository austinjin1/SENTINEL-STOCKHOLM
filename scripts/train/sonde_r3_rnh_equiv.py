#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R-NH official-code equivalence check (`docs/preregistration/sonde_round3_amendment.md` §4.6).

A reference check on train-block rows. It runs under the P3-1 development gate (`guard.require_development`), and
every registry row carries `extra.pre_review = true`.

**Fixed before any run:**
- **Data:** the stamped step-1 build, imported from `scripts/train/sonde_v2_step1.py`: train-role sites × train
  block; fold 0 of the seeded 5-fold basin-group split held out; 15 % of in-fold groups for early stopping; the
  perfect-prog product of use "step1". Then the stamped `V2Tensors` (L = 14, no hourly channels: R-NH has none),
  exactly as the stamped HF phase builds them.
- **Target:** `temp_c_mean`. Its model space is its original units.
- **Model A:** the stamped `sonde_v2.nets.RNH`, configuration R1 (CMAL head, hidden 128), built by the stamped
  `train_v2.build_model`.
- **Model B:** NeuralHydrology 1.13.0 `HandoffForecastLSTM`, the official code, opened and sha-pinned in the code-pin
  entry.
  - It is imported from the separate environment `sentinel_nh` by appending that environment's site-packages to
    `sys.path` (`sentinel2`'s own packages keep precedence; nothing is installed into `sentinel2`).
  - Same sizes: hindcast and forecast hidden 128, CMAL with 3 components.
  - State hand-off FC [128], tanh.
  - Same inputs: the stamped daily channels as hindcast inputs; NWP fields + availability flags + lead one-hot +
    deterministic future inputs as forecast inputs; the stamped statics plus a HUC2 one-hot as static attributes.
- **Training:** one shared loop for both, with the stamped `train_v2` recipe: AdamW lr 1e-3, weight decay 1e-5,
  batch 256, 800 steps per epoch, ≤ 30 epochs, patience 4, early stopping on ≤ 30,000 rows, clip 1, fp16 autocast.
  Seed 0, identical row draws.
- **Loss:** the element-wise masked CMAL negative log-likelihood of each model's own parameterisation (the stamped
  `CMALHead.nll`; NeuralHydrology's asymmetric-Laplace mixture formula of `MaskedCMALLoss`).
- **Score:** held-out rows (issue ≥ 2015-10-01 inside the train block, target-variable issue rule, leads 1–14).
  - 19 quantiles by bisection on each model's mixture CDF.
  - CRPS in original units with the stamped `evaluate.score_rows` (plausible-range clip, back-transform); mean over
    rows.
- **Pass rule:** |mean CRPS_B − mean CRPS_A| / mean CRPS_A ≤ 0.02. Otherwise both are reported, and the better one
  becomes the R-NH form for every R-NH reference of the round-3 amendment.

    python -B scripts/train/sonde_r3_launch.py --name rnh_equiv_ours -- scripts/train/sonde_r3_rnh_equiv.py --phase fit --model ours
    python -B scripts/train/sonde_r3_launch.py --name rnh_equiv_nh   -- scripts/train/sonde_r3_rnh_equiv.py --phase fit --model nh
    python -B scripts/train/sonde_r3_launch.py --name rnh_equiv_score -- scripts/train/sonde_r3_rnh_equiv.py --phase score
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

TARGET = "temp_c_mean"
NH_SITE = Path("/home/bcheng/miniconda3/envs/sentinel_nh/lib/python3.11/site-packages")
RUN = paths.RUNS_ROOT / "sonde" / "round3" / "rnh_equiv"
TAUS = torch.linspace(0.05, 0.95, 19)
PASS_REL = 0.02
EXIT_RESUME = 75


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _step1():
    spec = importlib.util.spec_from_file_location("sonde_v2_step1", REPO / "scripts" / "train" / "sonde_v2_step1.py")
    s1 = importlib.util.module_from_spec(spec)
    sys.modules["sonde_v2_step1"] = s1
    spec.loader.exec_module(s1)
    return s1


def build():
    """The stamped step-1 data, rows and tensors (no hourly channels)."""
    from sentinel.models.sonde_v2.data_v2 import V2Tensors
    from sentinel.models.sonde_v2.prep import NOT_MODELLED
    s1 = _step1()
    data, prod, fit, es, held, info = s1.setup()
    sreg = pd.read_parquet(paths.PROCESSED / "sites" / "sites.parquet").set_index("site_key")["utc_offset_h"]
    utc = {s_: float(sreg.get(f"USGS-{s_}", -6.0)) for s_ in data.sites}
    ten = V2Tensors(data, variables=[v for v in data.cube.variables if v not in NOT_MODELLED], L=s1.D.L,
                    use_weather=True, hourly=False, utc_offset=utc, stat_sites=fit)
    ten.set_products("train", prod.pp, stat_sites=fit)
    tsi, tti = ten.train_rows(fit, "train", [TARGET])
    esi, eti = ten.train_rows(es, "train", [TARGET])
    hsi, hti = s1.eval_rows(data, held)
    k = data.cube.var_index(TARGET)
    keep = data.issue_ok(TARGET, hsi, hti)
    return s1, data, prod, ten, (tsi, tti), (esi, eti), (hsi[keep], hti[keep]), info, k


# ------------------------------------------------------------------ model B: the official NeuralHydrology class
def _nh_imports():
    if str(NH_SITE) not in sys.path:
        sys.path.append(str(NH_SITE))           # appended: sentinel2's numpy/pandas/torch keep precedence
    from neuralhydrology.modelzoo.handoff_forecast_lstm import HandoffForecastLSTM
    from neuralhydrology.utils.config import Config
    return HandoffForecastLSTM, Config


def nh_names(ten, n_huc: int):
    n_dyn = ten.st.n_dyn
    F2 = 2 * ten.products["train"].shape[-1]
    L = ten.L
    hind = [f"d{c:03d}" for c in range(n_dyn)]
    fore = [f"nwp{c:02d}" for c in range(F2)] + [f"lead{c:02d}" for c in range(L)] + [f"fdet{c}" for c in range(4)]
    stat = [f"s{c:03d}" for c in range(ten.st.static.shape[1])] + [f"huc{c:02d}" for c in range(n_huc)]
    return hind, fore, stat


def nh_model(ten):
    HandoffForecastLSTM, Config = _nh_imports()
    n_huc = int(ten.st.n_huc)
    hind, fore, stat = nh_names(ten, n_huc)
    C = int(ten.st.context)
    cfg = Config({"model": "handoff_forecast_lstm", "head": "cmal", "n_distributions": 3, "output_activation": "linear",
                  "hidden_size": 128,
                  "hindcast_hidden_size": 128, "forecast_hidden_size": 128, "output_dropout": 0.2,
                  "initial_forget_bias": None, "seq_length": C + ten.L, "forecast_seq_length": ten.L,
                  "forecast_overlap": 0, "target_variables": [TARGET], "hindcast_inputs": hind,
                  "forecast_inputs": fore, "static_attributes": stat, "hydroatlas_attributes": [],
                  "evolving_attributes": [], "statics_embedding": None, "dynamics_embedding": None,
                  "nan_handling_method": None, "timestep_counter": False, "nan_handling_pos_encoding_size": 0,
                  "state_handoff_network": {"type": "fc", "hiddens": [128], "activation": "tanh", "dropout": 0.0}})
    return HandoffForecastLSTM(cfg), (hind, fore, stat, n_huc)


def nh_data(bt: dict, names) -> dict:
    hind, fore, stat, n_huc = names
    x = bt["x_dyn"]
    B, L = x.shape[0], bt["x_fdet"].shape[1]
    f = torch.cat([bt["nwp_x"][0], torch.eye(L, device=x.device, dtype=x.dtype)[None].expand(B, -1, -1),
                   bt["x_fdet"]], -1)
    s = torch.cat([bt["x_static"], torch.nn.functional.one_hot(bt["huc"].long(), n_huc).to(x.dtype)], -1)
    return {"x_d_hindcast": {n: x[..., i:i + 1] for i, n in enumerate(hind)},
            "x_d_forecast": {n: f[..., i:i + 1] for i, n in enumerate(fore)}, "x_s": s}


def nh_params(model, bt, names) -> dict:
    out = model(nh_data(bt, names))["y_forecast"]
    return {k: out[k].float() for k in ("mu", "b", "tau", "pi")}            # (B, L, K)


def nh_nll(p: dict, y: torch.Tensor) -> torch.Tensor:
    """NeuralHydrology's asymmetric-Laplace mixture log-likelihood (MaskedCMALLoss), masked per element."""
    m = torch.isfinite(y)
    yy = torch.where(m, y, torch.zeros_like(y))[..., None]
    t, b, mu, pi = p["tau"], p["b"], p["mu"], p["pi"]
    e = yy - mu
    ll = torch.log(t) + torch.log(1 - t) - torch.log(b) - torch.maximum(t * e, (t - 1) * e) / b
    lse = torch.logsumexp(torch.log(pi + 1e-8) + ll, -1)
    return -torch.where(m, lse, torch.zeros_like(lse)).sum() / m.sum().clamp(min=1)


def nh_quantiles(p: dict, iters: int = 60) -> torch.Tensor:
    """(B, L, 19) quantiles by bisection on the mixture CDF of NeuralHydrology's parameterisation."""
    t, b, mu, pi = (p[k][..., None, :] for k in ("tau", "b", "mu", "pi"))   # (B, L, 1, K)
    lo = (mu - 50 * b).min(-1).values.expand(*mu.shape[:-2], len(TAUS)).clone()
    hi = (mu + 50 * b).max(-1).values.expand_as(lo).clone()
    taus = TAUS.to(mu.device)
    for _ in range(iters):
        mid = (lo + hi) / 2
        e = mid[..., None] - mu
        cdf = torch.where(e < 0, t * torch.exp((1 - t) * e / b), 1 - (1 - t) * torch.exp(-t * e / b))
        c = (pi * cdf).sum(-1)
        below = c < taus
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return (lo + hi) / 2


# ------------------------------------------------------------------ shared loop
def _to(b: dict, dev):
    out = {}
    for k, v in b.items():
        if isinstance(v, list):
            out[k] = [torch.as_tensor(np.asarray(x)).to(dev).float() if np.asarray(x).dtype != bool
                      else torch.as_tensor(np.asarray(x)).to(dev) for x in v]
        elif isinstance(v, np.ndarray):
            t = torch.as_tensor(v)
            out[k] = t.to(dev).float() if t.dtype in (torch.float16, torch.float64, torch.float32) else t.to(dev)
    return out


def make(which: str, ten):
    if which == "ours":
        from sentinel.models.sonde_v2 import train_v2 as TV
        cfg = TV.TrainConfig(kind="rnh", rnh_target=TARGET, head="cmal", hidden_f=128)
        model = TV.build_model(cfg, ten)
        k = ten.variables.index(TARGET)
        from sentinel.models.sonde_v2.nets import CMALHead

        def loss(bt):
            out = model(bt["x_dyn"], bt["x_static"], bt["huc"], bt["nwp_x"], bt["nwp_m"], bt["x_fdet"])
            return CMALHead.nll(out, bt["y"][..., k:k + 1])

        def quant(bt):
            out = model(bt["x_dyn"], bt["x_static"], bt["huc"], bt["nwp_x"], bt["nwp_m"], bt["x_fdet"])
            return model.quantiles(out)[..., 0, :]                               # (B, L, 19)
        return model, loss, quant
    model, names = nh_model(ten)
    k = ten.variables.index(TARGET)
    return (model, lambda bt: nh_nll(nh_params(model, bt, names), bt["y"][..., k]),
            lambda bt: nh_quantiles(nh_params(model, bt, names)))


def phase_fit(which: str, device: str, max_minutes: float = 95.0) -> int:
    from sentinel.models.sonde_r3 import guard
    g = guard.require_development(f"R-NH equivalence fit ({which})")
    t0 = time.time()
    s1, data, prod, ten, fit, es, held, info, _ = build()
    ck = RUN / which
    ck.mkdir(parents=True, exist_ok=True)
    if (ck / "DONE").exists():
        log(f"[{which}] DONE exists")
        return 0
    if device.startswith("cuda"):
        from sentinel.models.sonde_v2 import gpu_entry as GE
        gpu = GE.acquire_card(f"sonde_r3_rnh_equiv_{which}", prefer=1, log=log)   # sets CUDA_VISIBLE_DEVICES
        log(f"[{which}] GPU {gpu}")
        device = "cuda"                                     # the one visible card
    torch.manual_seed(0)
    model, loss_f, _ = make(which, ten)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    rng = np.random.default_rng(0)
    esi, eti = es
    if esi.size > 30_000:
        sel = np.random.default_rng(0).choice(esi.size, 30_000, replace=False)
        esi, eti = esi[sel], eti[sel]
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "history": []}
    if (ck / "last.pt").exists():
        sd = torch.load(ck / "last.pt", map_location=device)
        model.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"]); scaler.load_state_dict(sd["scaler"])
        state = sd["state"]
        rng = np.random.default_rng(state["epoch"])
    tsi, tti = fit
    ep_min = max([h["minutes"] for h in state["history"]], default=0.0)
    while state["epoch"] < 30 and state["bad"] < 4:
        if (time.time() - t0) / 60 + 1.2 * ep_min > max_minutes:
            log(f"[{which}] budget; resume with the same command (exit {EXIT_RESUME})")
            return EXIT_RESUME
        te = time.time()
        model.train()
        tot = 0.0
        for _ in range(800):
            idx = rng.integers(0, tsi.size, 256)
            bt = _to(ten.batch(tsi[idx], tti[idx], "train"), device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                loss = loss_f(bt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss)
        model.eval()
        with torch.no_grad():
            es_l = []
            for a in range(0, esi.size, 1024):
                bt = _to(ten.batch(esi[a:a + 1024], eti[a:a + 1024], "train"), device)
                es_l.append(float(loss_f(bt)) * min(1024, esi.size - a))
            es_loss = sum(es_l) / max(esi.size, 1)
        state["epoch"] += 1
        m_ = (time.time() - te) / 60
        ep_min = max(ep_min, m_)
        state["history"].append({"epoch": state["epoch"], "train": tot / 800, "es": es_loss, "minutes": m_})
        if es_loss < state["best"]:
            state["best"], state["bad"] = es_loss, 0
            torch.save(model.state_dict(), ck / "best.pt")
        else:
            state["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "state": state}, ck / "last.pt")
        log(f"[{which}] epoch {state['epoch']}: train {tot / 800:.4f} es {es_loss:.4f} ({m_:.1f} min)")
    (ck / "DONE").write_text(json.dumps({**state, "codepin_row": g["codepin_row"], "n_fit_rows": int(tsi.size),
                                         "n_es_rows": int(esi.size), "pp_sha256": prod.info["pp_sha256"]},
                                        indent=1, default=str))
    return 0


def phase_score(device: str) -> int:
    from sentinel.core.registry import log_result
    from sentinel.models.sonde.evaluate import score_rows
    from sentinel.models.sonde_r3 import guard
    g = guard.require_development("R-NH equivalence score")
    s1, data, prod, ten, fit, es, held, info, k_cube = build()
    hsi, hti = held
    if device.startswith("cuda"):
        from sentinel.models.sonde_v2 import gpu_entry as GE
        GE.acquire_card("sonde_r3_rnh_equiv_score", prefer=1, log=log)          # sets CUDA_VISIBLE_DEVICES
        device = "cuda"
    res = {}
    for which in ("ours", "nh"):
        ck = RUN / which
        if not (ck / "DONE").exists():
            raise SystemExit(f"{which}: not fitted")
        model, _, quant = make(which, ten)
        model.load_state_dict(torch.load(ck / "best.pt", map_location=device))
        model = model.to(device).eval()
        k = ten.variables.index(TARGET)
        rows = []
        with torch.no_grad():
            for a in range(0, hsi.size, 1024):
                b = ten.batch(hsi[a:a + 1024], hti[a:a + 1024], "train")
                bt = _to(b, device)
                qz = quant(bt).float().cpu().numpy()                               # (n, L, 19) standardised
                cm, cs, yz = b["clim_mean"][..., k], b["clim_sd"][..., k], b["y"][..., k]
                for li in range(qz.shape[1]):
                    ok = np.isfinite(yz[:, li]) & b["clim_ok"][:, li, k]
                    if not ok.any():
                        continue
                    qm = cm[ok, li, None] + cs[ok, li, None] * qz[ok, li]
                    ym = cm[ok, li] + cs[ok, li] * yz[ok, li]
                    sites = np.asarray(data.sites)[hsi[a:a + 1024][ok]]
                    rows.append(score_rows(TARGET, qm, ym, sites, data.cube.dates[hti[a:a + 1024][ok]], li + 1,
                                           which))
        df = pd.concat(rows, ignore_index=True)
        res[which] = {"mean_crps": float(df["crps"].mean()), "n_rows": int(len(df)),
                      "per_lead": df.groupby("h")["crps"].mean().round(5).to_dict()}
    a, b_ = res["ours"]["mean_crps"], res["nh"]["mean_crps"]
    rel = (b_ - a) / a
    verdict = "pass" if abs(rel) <= PASS_REL else ("nh_better" if rel < 0 else "ours_better")
    out = {"target": TARGET, "results": res, "rel_diff_nh_minus_ours": rel, "pass_rel": PASS_REL, "verdict": verdict,
           "nh_handoff_sha256": _sha(NH_SITE / "neuralhydrology" / "modelzoo" / "handoff_forecast_lstm.py"),
           "codepin_row": g["codepin_row"], "pre_review": True}
    (RUN / "RESULT.json").write_text(json.dumps(out, indent=1))
    for which in ("ours", "nh"):
        log_result(workstream="M1-sonde", experiment="sonde_r3/rnh_equivalence", model=f"rnh_R1_{which}",
                   metric="mean_crps_heldout_temp", value=res[which]["mean_crps"], split="train",
                   n=res[which]["n_rows"], target=TARGET,
                   notes="R-NH official-code equivalence check (amendment §4.6), step-1 fold, train block",
                   extra={"pre_review": True, "codepin_row": g["codepin_row"],
                          "codepin_file_sha256": g["codepin_file_sha256"], "per_lead": res[which]["per_lead"],
                          "verdict": verdict, "rel_diff_nh_minus_ours": rel})
    log(json.dumps(out, indent=1))
    return 0


def phase_smoke() -> int:
    """CPU shape check on 8 real rows (no fit, no registry row): both models run a forward pass and a loss."""
    s1, data, prod, ten, fit, es, held, info, _ = build()
    tsi, tti = fit
    bt = _to(ten.batch(tsi[:8], tti[:8], "train"), "cpu")
    for which in ("ours", "nh"):
        model, loss_f, quant = make(which, ten)
        q = quant(bt)
        log(f"[smoke] {which}: loss {float(loss_f(bt)):.4f}, quantiles {tuple(q.shape)}, "
            f"monotone {bool((q.diff(dim=-1) >= -1e-4).all())}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "fit", "score"), required=True)
    ap.add_argument("--model", choices=("ours", "nh"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.phase == "smoke":
        return phase_smoke()
    if a.phase == "fit":
        return phase_fit(a.model, a.device)
    return phase_score(a.device)


if __name__ == "__main__":
    raise SystemExit(main())
