# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""MF-LSTM-NWP: Hy2DL's own ``MF2LSTM`` class, run unchanged behind a thin data-interface adapter.

Authority: `docs/preregistration/sonde_round3_amendment.md` §4.4 (with §2.7, §2.8, §3.1; the file pin is in §14.1).
The adapter plugs the class into the shared round-3 loop (`train_hx`): the loop calls ``model(bt)``, then
:meth:`MF2LSTMRef.own_loss` and :meth:`MF2LSTMRef.own_quantiles`.

**Hy2DL code used.** Author repository `eduardoAcunaEspinoza/Hy2DL`, commit `d328bcb9…`, BSD-3-Clause.
- It runs from the pinned clone in `vendor/`, imported by appending the clone's `src` to `sys.path`.
- No Hy2DL code is copied into this repository, and the clone is never edited.
- Everything Hy2DL's model path imports (torch, numpy, yaml, tqdm, xarray) is in `sentinel2`, so the `sentinel_nh`
  bridge is not used.

| Hy2DL file | What is used |
|---|---|
| `modelzoo/mf2lstm.py` | class `MF2LSTM`, unchanged; sha256 checked at import against amendment §14.1 |
| `modelzoo/inputlayer.py` | `InputLayer` (built by the class): masked-mean group embeddings, frequency flag |
| `modelzoo/head.py`, `modelzoo/factory.py` | `MDN` through `get_head` (Hy2DL's own probabilistic head) |
| `utils/distributions.py` | `AsymmetricLaplaceMixture`: its `calc_cdf` gives the quantiles |
| `training/loss.py` | `NLL` through `hy2dl.training.get_loss`: the training loss |
| `utils/config.py` | `Config`; every one of its checks runs |
| `datasetzoo/basedataset.py` | `BaseDataset._add_noise_ar`: the sigmoid-scaled teacher-forcing noise |

The class has two modes:
- `forward_tf` (training): one `nn.LSTM` runs the daily steps, then the hourly steps, then the 72 forecast hours,
  teacher-forced with the observed target over the horizon;
- `forward_ar` (evaluation): the same cell unrolled step by step, feeding back the predicted mixture mean.

**Import detail (environment).** Hy2DL's dataset module needs `xarray_tensorstore` and `dask.distributed`, for its
zarr/tensorstore loader. Neither package is in `sentinel2` or in `sentinel_nh`. Nothing is installed. Instead:
- The one dataset function the model path needs, `_add_noise_ar`, is compiled from the clone's source (an AST
  extract of that function, unchanged) and called as Hy2DL calls it.
- `Config._check_metrics` imports `hy2dl.evaluation.registry`, but the `hy2dl.evaluation` package `__init__` also
  imports the testers, and through them the dataset module. That package is therefore created without running its
  `__init__`. `registry.py` and `metrics.py` load from the clone unchanged, so the check still runs against Hy2DL's
  own metric registry.
- No Hy2DL tester, dataset or trainer is used.

**Configuration.** The clone holds no example config for `MF2LSTM`, so every value comes from Hy2DL's own example
configs or the `Config` defaults:
- `hidden_size`: **128**, Hy2DL's default for its multi-frequency LSTM. Source: `examples/configs/mfLSTM_camels_us.yml`
  (`hidden_size: 128`); also `mfLSTM_camels_us_ForcingsPerFreq.yml` and `camels_de_1h.yml`.
  - Configurations (§4.4): **M1** = 128, **M2** = 256.
- Also from `mfLSTM_camels_us.yml`:
  - `custom_seq_processing`: 1D 351 steps × 24 h, then 1h 336 steps (8,760 h);
  - `custom_seq_processing_flag: true` (a frequency flag); `dropout_rate` 0.4; `initial_forget_bias` 3.
- `dynamic_embedding: {hiddens: [10]}`, from `mfLSTM_camels_us_ForcingsPerFreq.yml`, the MF-LSTM example with
  different inputs per frequency. The class needs one embedding per input group.
- `nan_handling_method: masked_mean`, which is the class's design.
- `nan_probabilistic_masking` and `forecast_counter` stay off (the `Config` defaults). The clone records no MF2LSTM
  masking probabilities.
- **Head:** Hy2DL's own probabilistic head, as §4.4 asks (`examples/configs/camels_us_mdn_cmal.yml`, the CMAL of
  Klotz et al. 2022):
  - `head: mdn`;
  - `distribution: laplacian`: a mixture of asymmetric Laplace densities, each with loc, scale and kappa, in the
    target's standardised space;
  - `num_mixture_components: 3`; `loss: nll`.
- `ar_teacher_forcing: true` (default); `seq_length_forecast` = `predict_last_n` = 72.

**Data interface (§4.4: the only adaptation).**
- **Assimilated and fed-back signal.** The WQ target takes the place of discharge. It is read from `bt["yh_path"]`:
  the same standardisation as `yh`, and so the head's output space. Single target.
- **`PATH_BEFORE = 337` hindcast hours** of `yh_path`: the 336 lag-1 values of the hourly hindcast, plus the last
  hindcast hour for forecast step 0. The driver must set `hxt.path_before = PATH_BEFORE`.
- **Hindcast, 1D group** (351 steps): `x_dyn` rows d − 364 … d − 14, all stamped daily channels.
  - This is Hy2DL's own split: 351 daily blocks, then 336 hours, i.e. 8,760 h ending at the issue time.
  - Hy2DL averages hourly data in 24-h blocks. Here the blocks are the stamped daily rows of the same calendar days.
- **Hindcast, 1h groups** (336 steps, the hours of days d − 13 … d):
  - `hourly`: `x_hourly`, 16 channels;
  - `ar`: the target at the previous hour, as in Hy2DL's `<target>_shift1` layout (its MF2LSTM figures: a lagged
    target group at every hindcast step).
- **No separate target group on the daily steps.** The target's daily history is already among the co-located
  variables of `x_dyn`. A daily mean of the `yh`-standardised hourly target would need 8,424 more hours of `yh_path`
  per row.
- **Forecast groups** (72 hours; decoder hour k reads lead day k // 24):
  - `fc`: `fc_h` (8) ‖ that lead day's `nwp_x` (fields and availability flags) ‖ that lead day's `x_fdet` (4);
  - `ar`: the target at the previous hour.
- **Batch keys not passed:**
  - `nwp_m` equals the temperature availability flag inside `nwp_x`;
  - `has_hourly`: a site without an hourly table has all-zero hourly channels and flags;
  - `yh`: the 5 leads are inside `yh_path`;
  - `ah` (diel anchor) and `yd` (daily targets): the class has no anchor and no daily heads.
- **Teacher forcing** (training only). The forecast `ar` inputs at steps 0 … 71 are the observed target at the last
  hindcast hour and at leads 1 … 71 h, perturbed by Hy2DL's `_add_noise_ar`:
  - x → x + x·ε·0.2 / (1 + e^{−(k − 6)}), with ε ~ N(0, 1), at step k = 1 … 72.
- **Evaluation.**
  - The forecast `ar` inputs are [target at the last hindcast hour, NaN × 71]. The class reads step 0 only, then
    feeds back its predictions. Targets of forecast hours are never passed (tested).
  - Hy2DL's dataset adds the same noise in every period; at evaluation it touches only step 0, with sd factor
    0.2 / (1 + e⁵) ≈ 1.3e-3. The adapter adds none, so predictions are deterministic.
- **Statics:** `x_static` ‖ one-hot HUC, through Hy2DL's identity static embedding (its default). Hy2DL has no
  categorical input.
- **Missing values.** The inputs keep the stamped zero-plus-flag convention, so Hy2DL's masked mean drops only an `ar`
  group, at hours where the target is NaN, as Hy2DL does for discharge.
- **Devices.** Two Hy2DL tensors are plain attributes, not buffers: the `InputLayer` frequency flags (built on
  `cfg.device`) and the `NLL` target weights. `MF2LSTMRef._apply` moves them with the module.

**Loss** (:meth:`MF2LSTMRef.own_loss`). Hy2DL's `NLL` of the mixture, over **all 72 forecast hours** that have a finite
target, not only the 5 scored leads:
- At inference, every step's prediction is the next step's input, so the whole trajectory must be supervised.
- Hy2DL trains its forecast models over `predict_last_n` steps covering the horizon.
- The NLL is evaluated in fp32.

**Quantiles** (:meth:`MF2LSTMRef.own_quantiles`). The 19 levels 0.05 … 0.95 at the 5 scored leads (decoder steps 5,
11, 23, 47, 71):
- by bisection on the mixture CDF (`calc_cdf`), on one common bracket per row and lead, so they are monotone;
- Hy2DL's own `quantile()` (Newton, tolerance 1e-3) is not used.

**Training recipe:** the shared loop's (`train_hx`), as for the other network references (§2.8 tuning parity). Hy2DL's
`BaseTrainer` is not used.

**§4.4: met, open, and outside this file.**
- **Met.** Every item of §4.4:
  - Hy2DL's own class, with one cell over the daily steps, the hourly steps and the forecast;
  - teacher forcing with Hy2DL's noise in training, and the autoregressive unroll at inference;
  - the target as the assimilated and fed-back signal; the stated hindcast and forecast groups; one target;
  - the default and 2× hidden sizes; Hy2DL's own probabilistic head.
- **Open** (choices §4.4 does not fix; the clone has no MF2LSTM config):
  - the non-data settings come from Hy2DL's other example configs, as listed above: embedding width 10, dropout,
    forget bias, head form;
  - probabilistic masking is off;
  - the daily steps have no separate target group.
- **Outside this file:**
  - `train_hx.build_model` has no arm for this class yet;
  - the driver must set `hxt.path_before = PATH_BEFORE`.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from sentinel.models.sonde_v2.nets import TAUS

from .hx_data import H_FC
from .nets_hx import LEAD_STEPS

HY2DL_ROOT = Path("/home/bcheng/STOCKHOLM/vendor/eduardoAcunaEspinoza_Hy2DL")
HY2DL_SRC = HY2DL_ROOT / "src"
HY2DL_COMMIT = "d328bcb973c4234d56fbce6c2ac9077f9734b27f"
MF2LSTM_FILE = HY2DL_SRC / "hy2dl" / "modelzoo" / "mf2lstm.py"
MF2LSTM_SHA256 = "44681b83b0a2d6405c8da168f67bb40901e97ade9dd82543cb4c15520fba7b22"   # amendment §14.1

N_DAILY = 351                          # Hy2DL mfLSTM_camels_us.yml: custom_seq_processing 1D n_steps (freq_factor 24)
N_HOURLY = 336                         # ... 1h n_steps (freq_factor 1); = the stamped 336-h hourly hindcast
PATH_BEFORE = N_HOURLY + 1             # lag-1 target at each hourly hindcast step + the last hindcast hour (step 0)
DEFAULT_HIDDEN = 128                   # Hy2DL examples/configs/mfLSTM_camels_us.yml: hidden_size
EMBED_HIDDENS = [10]                   # Hy2DL examples/configs/mfLSTM_camels_us_ForcingsPerFreq.yml: dynamic_embedding
AR_VAR = "y_lag1"                      # the target at the previous hour (Hy2DL's "<target>_shift1" role)
CONFIGS = {"M1": {"model": {"hidden_size": DEFAULT_HIDDEN}},
           "M2": {"model": {"hidden_size": 2 * DEFAULT_HIDDEN}}}


class Hy2DL(NamedTuple):
    MF2LSTM: type
    Config: type
    get_loss: Callable
    add_noise_ar: Callable            # BaseDataset._add_noise_ar(self, x), compiled unchanged from the clone


_LIB: Hy2DL | None = None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _evaluation_package() -> None:
    """Register ``hy2dl.evaluation`` without running its ``__init__`` (which imports the testers and the dataset
    module, whose loader dependencies are absent); its ``registry`` and ``metrics`` modules then load unchanged."""
    name = "hy2dl.evaluation"
    if name not in sys.modules:
        pkg_dir = HY2DL_SRC / "hy2dl" / "evaluation"
        spec = importlib.util.spec_from_file_location(name, pkg_dir / "__init__.py",
                                                      submodule_search_locations=[str(pkg_dir)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[name] = pkg
        sys.modules["hy2dl"].evaluation = pkg
    importlib.import_module("hy2dl.evaluation.metrics")          # fills Hy2DL's metric registry (decorators)


def _dataset_method(name: str) -> Callable:
    """Compile one method of Hy2DL's ``BaseDataset`` from the pinned clone's source, unchanged (AST extract), for use
    without importing the dataset module."""
    path = HY2DL_SRC / "hy2dl" / "datasetzoo" / "basedataset.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "BaseDataset":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == name and not fn.decorator_list:
                    ns: dict = {"torch": torch}
                    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)   # noqa: S102
                    return ns[name]
    raise LookupError(f"BaseDataset.{name} not found in {path}")


def library() -> Hy2DL:
    """Hy2DL's classes from the pinned clone (its ``src`` appended to ``sys.path``; ``sentinel2`` packages first)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if file_sha256(MF2LSTM_FILE) != MF2LSTM_SHA256:
        raise RuntimeError(f"{MF2LSTM_FILE} does not match the sha256 pinned in amendment §14.1")
    if str(HY2DL_SRC) not in sys.path:
        sys.path.append(str(HY2DL_SRC))
    import hy2dl
    if Path(hy2dl.__file__).resolve().parent != (HY2DL_SRC / "hy2dl").resolve():
        raise ImportError(f"hy2dl resolves to {hy2dl.__file__}, not the pinned clone {HY2DL_SRC}")
    _evaluation_package()
    from hy2dl.modelzoo.mf2lstm import MF2LSTM
    from hy2dl.training import get_loss
    from hy2dl.utils.config import Config
    _LIB = Hy2DL(MF2LSTM, Config, get_loss, _dataset_method("_add_noise_ar"))
    return _LIB


def clone_head() -> str:
    """The commit checked out in the clone (``.git/HEAD``), for the parity log."""
    head = HY2DL_ROOT / ".git" / "HEAD"
    return head.read_text().strip() if head.exists() else "unknown"


def names(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i:03d}" for i in range(n)]


def hy2dl_config(n_daily: int, n_hourly: int, n_fc: int, n_static: int, n_huc: int, hidden_size: int) -> dict:
    """The Hy2DL configuration dictionary (see the module docstring for the source of every value)."""
    return {
        "model": "mf2lstm",
        "hidden_size": int(hidden_size),
        "dropout_rate": 0.4,
        "initial_forget_bias": 3.0,
        "seq_length_hindcast": N_DAILY * 24 + N_HOURLY,
        "custom_seq_processing": {"1D": {"n_steps": N_DAILY, "freq_factor": 24},
                                  "1h": {"n_steps": N_HOURLY, "freq_factor": 1}},
        "custom_seq_processing_flag": True,
        "dynamic_input": {"1D": {"daily": names("d", n_daily)},
                          "1h": {"hourly": names("h", n_hourly), "ar": [AR_VAR]}},
        "dynamic_embedding": {"hiddens": list(EMBED_HIDDENS)},
        "nan_handling_method": "masked_mean",
        "seq_length_forecast": H_FC,
        "predict_last_n": H_FC,
        "forecast_input": names("f", n_fc),
        "pseudo_forecast_ar_input": [AR_VAR],
        "ar_teacher_forcing": True,
        "static_input": names("s", n_static) + names("huc", n_huc),
        "head": "mdn",
        "distribution": "laplacian",
        "num_mixture_components": 3,
        "loss": "nll",
        "target": ["y"],
        "device": "cpu",
    }


def mixture_quantiles(dist, params: dict, weights: torch.Tensor, taus=TAUS, iters: int = 60) -> torch.Tensor:
    """Quantiles (B, N, T, Q) of a Hy2DL mixture (params[k] and weights (B, N, K, T)) by bisection on its own
    ``calc_cdf``. One bracket per (row, step, target) for all levels, widened until it holds the outer levels, so
    the result is monotone in the level; a running maximum guards floating-point ties."""
    with torch.no_grad():
        p = {k: v.float() for k, v in params.items()}
        w = weights.float()
        B, N, _, T = w.shape
        t = torch.as_tensor(taus, dtype=torch.float32, device=w.device).flatten()
        Q = t.numel()
        lo = (p["loc"] - p["scale"]).amin(-2)                                  # (B, N, T)
        hi = (p["loc"] + p["scale"]).amax(-2)
        step = (hi - lo).clamp(min=1e-3)
        for _ in range(64):
            low_bad = dist.calc_cdf(params=p, weights=w, x=lo) >= t[0]
            high_bad = dist.calc_cdf(params=p, weights=w, x=hi) <= t[-1]
            if not bool(low_bad.any() or high_bad.any()):
                break
            lo = torch.where(low_bad, lo - step, lo)
            hi = torch.where(high_bad, hi + step, hi)
            step = step * 2
        pq = {k: v.repeat_interleave(Q, dim=1) for k, v in p.items()}           # (B, N·Q, K, T), level fastest
        wq = w.repeat_interleave(Q, dim=1)
        lo, hi = lo.repeat_interleave(Q, dim=1), hi.repeat_interleave(Q, dim=1)  # (B, N·Q, T)
        tq = t.repeat(N).view(1, N * Q, 1)
        for _ in range(iters):
            mid = (lo + hi) / 2
            below = dist.calc_cdf(params=pq, weights=wq, x=mid) < tq
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        q = ((lo + hi) / 2).view(B, N, Q, T).transpose(-1, -2)                 # (B, N, T, Q)
        return torch.cummax(q, dim=-1).values


class MF2LSTMRef(nn.Module):
    """Hy2DL's ``MF2LSTM`` (``self.net``, unchanged) on the shared round-3 batch. ``forward`` returns the class's own
    output: ``y_hat`` (B, 72, 1), and the mixture ``params`` / ``weights`` (B, 72, K, 1) over the 72 forecast hours."""

    def __init__(self, sample: dict, n_huc: int, *, hidden_size: int | None = None):
        super().__init__()
        lib = library()
        self.n_huc = int(n_huc)
        self.hidden_size = int(hidden_size if hidden_size is not None else DEFAULT_HIDDEN)
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        self.n_daily = int(sample["x_dyn"].shape[-1])
        self.n_hourly = int(sample["x_hourly"].shape[-1])
        self.n_fc = int(sample["fc_h"].shape[-1] + sum(x.shape[-1] for x in sample["nwp_x"])
                        + sample["x_fdet"].shape[-1])
        self.n_static = int(sample["x_static"].shape[-1])
        self.hy2dl_dict = hy2dl_config(self.n_daily, self.n_hourly, self.n_fc, self.n_static, self.n_huc,
                                       self.hidden_size)
        self.cfg = lib.Config(copy.deepcopy(self.hy2dl_dict), base_dir=HY2DL_ROOT)
        self.net = lib.MF2LSTM(self.cfg)
        self.hy2dl_loss = lib.get_loss(self.cfg)
        self._add_noise_ar = lib.add_noise_ar
        self._names = {"d": names("d", self.n_daily), "h": names("h", self.n_hourly), "f": names("f", self.n_fc)}

    # ------------------------------------------------------------------ devices
    def _apply(self, fn, *args, **kwargs):
        """Also move the two Hy2DL tensors that are plain attributes rather than buffers."""
        out = super()._apply(fn, *args, **kwargs)
        for layer in (self.net.emb_hc, self.net.emb_fc):
            if layer.flag_info.get("flag") is not None:
                layer.flag_info["flag"] = fn(layer.flag_info["flag"])
        if hasattr(self.hy2dl_loss, "target_weights"):
            self.hy2dl_loss.target_weights = fn(self.hy2dl_loss.target_weights)
        return out

    # ------------------------------------------------------------------ data interface
    @property
    def teacher_forcing(self) -> bool:
        """The class's own switch: ``forward_tf`` iff training and ``ar_teacher_forcing``."""
        return bool(self.net.training and self.net.ar_teacher_forcing)

    @staticmethod
    def target_path(bt: dict) -> torch.Tensor:
        """(B, PATH_BEFORE + 72) standardised target: hindcast hours (ti + 1)·24 − 337 … (ti + 1)·24 − 1, then
        forecast hours 1 … 72 (NaN missing), from ``bt["yh_path"]``."""
        if "yh_path" not in bt:
            raise KeyError("MF2LSTMRef needs batches with 'yh_path': set hxt.path_before = mf2lstm_ref.PATH_BEFORE")
        p = bt["yh_path"]
        if p.dim() != 3 or p.shape[-1] != 1:
            raise ValueError(f"yh_path must be (B, before + 72, 1) for one target, got {tuple(p.shape)}")
        before = p.shape[1] - H_FC
        if before < PATH_BEFORE:
            raise ValueError(f"yh_path carries {before} hindcast hours, MF2LSTMRef needs {PATH_BEFORE}")
        return p[:, before - PATH_BEFORE:, 0].float()

    def hy2dl_sample(self, bt: dict) -> dict:
        """Hy2DL's sample dictionary (``x_d_1D``, ``x_d_1h``, ``x_d_fc``, ``x_s``) from a shared torch batch."""
        xd = bt["x_dyn"].float()
        C = xd.shape[1]
        if C < N_DAILY + 14:
            raise ValueError(f"x_dyn has {C} days, expected ≥ {N_DAILY + 14}")
        daily = xd[:, C - 365:C - 14]                                         # rows d − 364 … d − 14
        hourly = bt["x_hourly"].float()
        if hourly.shape[1] != N_HOURLY:
            raise ValueError(f"x_hourly has {hourly.shape[1]} hours, expected {N_HOURLY}")
        day = torch.arange(H_FC, device=xd.device) // 24                       # decoder hour k → lead day k // 24
        nwp = torch.cat([x.float() for x in bt["nwp_x"]], -1)[:, day]
        fc = torch.cat([bt["fc_h"].float(), nwp, bt["x_fdet"].float()[:, day]], -1)
        path = self.target_path(bt)
        ar_hc = path[:, :N_HOURLY]                                             # target at hour h − 1, per hindcast hour
        if self.teacher_forcing:                                               # observed target over the horizon
            ar_fc = self._add_noise_ar(None, path[:, N_HOURLY:N_HOURLY + H_FC, None])[..., 0]
        else:                                                                  # step 0 only; predictions fed back
            ar_fc = torch.cat([path[:, N_HOURLY:N_HOURLY + 1],
                               torch.full_like(path[:, :H_FC - 1], float("nan"))], 1)
        x_s = torch.cat([bt["x_static"].float(), F.one_hot(bt["huc"].long(), self.n_huc).float()], -1)
        return {"x_d_1D": dict(zip(self._names["d"], daily.unbind(-1))),
                "x_d_1h": {**dict(zip(self._names["h"], hourly.unbind(-1))), AR_VAR: ar_hc},
                "x_d_fc": {**dict(zip(self._names["f"], fc.unbind(-1))), AR_VAR: ar_fc},
                "x_s": x_s}

    # ------------------------------------------------------------------ shared-loop hooks
    def forward(self, bt: dict) -> dict:
        return self.net(self.hy2dl_sample(bt))

    def own_loss(self, out: dict, bt: dict) -> torch.Tensor:
        """Hy2DL's NLL over the 72 forecast hours with a finite target (fp32)."""
        y = self.target_path(bt)[:, PATH_BEFORE:, None]                        # (B, 72, 1)
        pred = {"params": {k: v.float() for k, v in out["params"].items()}, "weights": out["weights"].float()}
        return self.hy2dl_loss(pred=pred, sample={"y_obs": y})

    def own_loss_weight(self, bt: dict) -> torch.Tensor:
        """The denominator of `own_loss`: Hy2DL's NLL is a masked mean over the finite forecast-hour targets (its
        `sum(valid) / n_valid`), so its weight is that count (entry 15)."""
        return torch.isfinite(self.target_path(bt)[:, PATH_BEFORE:]).sum()

    def own_quantiles(self, out: dict) -> torch.Tensor:
        """(B, 5, 1, 19) standardised quantiles at the scored leads."""
        params = {k: v[:, LEAD_STEPS] for k, v in out["params"].items()}
        return mixture_quantiles(self.net.head.distribution, params, out["weights"][:, LEAD_STEPS])

    def record(self) -> dict:
        """What the parity log records for this reference."""
        cfg = {k: v for k, v in self.hy2dl_dict.items()
               if k not in ("dynamic_input", "forecast_input", "static_input", "pseudo_forecast_ar_input")}
        cfg["n_inputs"] = {"1D/daily": self.n_daily, "1h/hourly": self.n_hourly, "1h/ar": 1, "fc/fc": self.n_fc,
                           "fc/ar": 1, "static": self.n_static, "static/huc_one_hot": self.n_huc}
        return {"code": "hy2dl.modelzoo.mf2lstm.MF2LSTM", "repository": "eduardoAcunaEspinoza/Hy2DL",
                "commit": HY2DL_COMMIT, "clone_head": clone_head(), "mf2lstm_sha256": file_sha256(MF2LSTM_FILE),
                "head": "Hy2DL MDN: asymmetric-Laplace mixture, 3 components",
                "loss": "Hy2DL NLL over the 72 forecast hours with a finite target",
                "quantiles": "19 levels at the 5 leads by bisection on the mixture CDF",
                "path_before": PATH_BEFORE, "config": cfg}
