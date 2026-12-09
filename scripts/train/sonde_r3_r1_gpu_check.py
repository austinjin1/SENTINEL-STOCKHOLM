# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 19 (the entry-17 re-check's R1), GPU check. Is a fit that stops on its time budget and resumes the
uninterrupted fit on a GPU? There, last.pt is loaded with map_location='cuda' and cuDNN runs the LSTMs.

It is a diagnostic on the synthetic rows of tests/test_sonde_r3_resume.py: no data and no registry row. It takes one
card through the lock helper and runs for about 3 minutes.

Usage (SENTINEL_GPUS selects the cards; one process per settings, since cuBLAS reads its variable at start):
    python -B scripts/train/sonde_r3_r1_gpu_check.py --parts A --out <a.json>
    python -B scripts/train/sonde_r3_r1_gpu_check.py --parts BC --out <bc.json>

Parts:
- A, production settings. Each train_hx arm: two uninterrupted fits and one fit stopped after every epoch.
  Mutants test the check's power: sonde_hx without the RNG restore, and the TFT without the cuDNN re-arm.
- B, torch.use_deterministic_algorithms(True). The same, so that kernel noise cannot hide a missing stream.
  The TFT cannot run in this mode, and its error is recorded.
- C, the cuDNN mechanism alone: a 2-layer LSTM with dropout, in deterministic mode, resumed with and without the
  re-arm."""

from __future__ import annotations

import os
import sys

PARTS = sys.argv[sys.argv.index("--parts") + 1] if "--parts" in sys.argv else ""
if PARTS == "BC":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"           # deterministic cuBLAS (parts B and C)
elif PARTS == "A":
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)             # production settings
import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import torch  # noqa: E402

from sentinel.models.sonde_r3 import train_hx as TR  # noqa: E402

spec = importlib.util.spec_from_file_location("t_resume", REPO / "tests" / "test_sonde_r3_resume.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
DEV = "cuda"
REAL = {"time": TR.time, "accumulate": TR.accumulate, "set_rng_state": TR.set_rng_state,
        "rearm_cudnn_dropout": TR.rearm_cudnn_dropout}


def fit(arm, targets, kw, pb, extra, ck: Path, segmented: bool, **mutate) -> dict:
    """One fit through train_hx.train: uninterrupted, or stopped by the budget after every epoch and resumed."""
    clock, seen = SimpleNamespace(t=1.0e9), []

    def spy(model, nps, cfg, device, scaler, amp):
        seen.append(copy.deepcopy(nps))
        return REAL["accumulate"](model, nps, cfg, device, scaler, amp)

    def hop(m):
        if m.startswith("[train] stage"):
            clock.t += 3 * 3600
    TR.time, TR.accumulate = SimpleNamespace(time=lambda: clock.t), spy
    for k, v in mutate.items():
        setattr(TR, k, v)
    try:
        cfg, h, status = T._cfg(arm, targets, kw, extra), T.RowHXT(pb), []
        for k in range(T.EPOCHS + 2):
            T._reseed(7 + k)                                     # a new process's global streams
            r = TR.train(cfg, h, T.FIT, T.ES, ck, use="train", device=DEV, log=hop if segmented else (lambda m: None))
            status.append(r["status"])
            if r["status"] == "done":
                break
    finally:
        for k, v in REAL.items():
            setattr(TR, k, v)
    last = torch.load(ck / "last.pt", map_location="cpu")
    return {"status": status, "hist": [(e["train"], e["es"]) for e in r["history"]], "model": last["model"],
            "seen": seen}


def cmp(a: dict, b: dict) -> dict:
    dp = max(float((a["model"][k].double() - b["model"][k].double()).abs().max()) for k in a["model"])
    return {"batches_equal": len(a["seen"]) == len(b["seen"]) and all(T._equal(x, y) for x, y in
                                                                       zip(a["seen"], b["seen"])),
            "losses_equal": a["hist"] == b["hist"], "params_bitwise": dp == 0.0, "max_abs_param_diff": dp}


def part_ab(work: Path, deterministic: bool) -> dict:
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    out = {}
    for arm, targets, kw, pb, extra in T.ARMS:
        extra = dict(extra, **({"amp": False} if arm.startswith("padron") else {}))   # Padrón: fp32 (paper)
        d = work / ("det" if deterministic else "prod") / arm
        try:
            a1, a2 = fit(arm, targets, kw, pb, extra, d / "a1", False), fit(arm, targets, kw, pb, extra, d / "a2", False)
            b = fit(arm, targets, kw, pb, extra, d / "b", True)
            row = {"segments": b["status"], "rerun_vs_uninterrupted": cmp(a1, a2), "resumed_vs_uninterrupted": cmp(a1, b)}
            if arm == "padron_tft":
                b2 = fit(arm, targets, kw, pb, extra, d / "b2", True)
                row["resumed2_vs_uninterrupted"] = cmp(a1, b2)
                no = {"rearm_cudnn_dropout": lambda device: None}
                ma, mb = fit(arm, targets, kw, pb, extra, d / "ma", False, **no), fit(arm, targets, kw, pb, extra,
                                                                                     d / "mb", True, **no)
                row["mutant_no_cudnn_rearm_resumed_vs_uninterrupted"] = cmp(ma, mb)
            if arm == "sonde_hx":
                m = fit(arm, targets, kw, pb, extra, d / "m", True, set_rng_state=lambda st, device: None)
                row["mutant_no_rng_restore_vs_uninterrupted"] = cmp(a1, m)
        except RuntimeError as e:                                  # an op with no deterministic kernel: a finding
            row = {"error": f"{type(e).__name__}: {e}"[:200]}
        out[arm] = row
        print(("det " if deterministic else "prod ") + arm, json.dumps(row), flush=True)
    return out


def part_c(work: Path) -> dict:
    """cuDNN's LSTM dropout state, alone: 3 epochs × 6 steps of a 2-layer LSTM (dropout 0.3) in deterministic mode."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    g = torch.Generator().manual_seed(0)
    X, Y = torch.randn(6, 4, 12, 8, generator=g), torch.randn(6, 4, 1, generator=g)

    def build():
        torch.manual_seed(5)                                     # what train() does at a segment's start
        net = torch.nn.Sequential()
        net.lstm = torch.nn.LSTM(8, 16, num_layers=2, dropout=0.3, batch_first=True)
        net.head = torch.nn.Linear(16, 1)
        net = net.to(DEV)
        return net, torch.optim.Adam(net.parameters(), 1e-2)

    def run(rearm: bool, resume: bool):
        net, opt = build()
        f = Path(tempfile.mkdtemp(dir=work)) / "last.pt"
        for ep in range(3):
            if resume and ep > 0:                                # a new segment, as train() resumes
                net, opt = build()
                sd = torch.load(f, map_location=DEV)
                net.load_state_dict(sd["model"])
                opt.load_state_dict(sd["opt"])
                TR.set_rng_state(sd["rng"], DEV)
            if rearm:
                TR.rearm_cudnn_dropout(DEV)
            net.train()
            for s in range(6):
                opt.zero_grad()
                h, _ = net.lstm(X[s].to(DEV))
                loss = ((net.head(h[:, -1]) - Y[s].to(DEV)) ** 2).mean()
                loss.backward()
                opt.step()
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "rng": TR.rng_state(DEV)}, f)
        return {"model": {k: v.cpu() for k, v in net.state_dict().items()}, "hist": [], "seen": []}

    def eq(a, b):
        c = cmp(a, b)
        return {"params_bitwise": c["params_bitwise"], "max_abs_param_diff": c["max_abs_param_diff"]}
    with_rearm = eq(run(True, False), run(True, True))
    without = eq(run(False, False), run(False, True))
    out = {"with_rearm_resumed_vs_uninterrupted": with_rearm, "without_rearm_resumed_vs_uninterrupted": without}
    print("cudnn", json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True, choices=["A", "BC"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sentinel.models.sonde_v2 import gpu_entry as GE
    card = GE.acquire_card("sonde_r3_r1_gpu_check", prefer=5, log=print)
    t0, work = time.time(), Path(tempfile.mkdtemp(prefix="r1_gpu_"))
    res = {"card": card, "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
           "device_name": torch.cuda.get_device_name(0), "parts": a.parts,
           "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    if a.parts == "A":
        res["A_production"] = part_ab(work, False)
    else:
        res["B_deterministic"] = part_ab(work, True)
        res["C_cudnn_lstm_dropout"] = part_c(work)
    res["minutes"] = round((time.time() - t0) / 60, 2)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
