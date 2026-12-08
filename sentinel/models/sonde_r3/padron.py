# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Comparator "re-implemented after Padrón et al. 2025": a TFT and an RNN encoder–decoder (RNNED).

Source: Padrón, Zappa, Bernhard & Bogner 2025, *HESS* 29:1685–1702, doi:10.5194/hess-29-1685-2025.

Authority:
- route file `sonde_round3_route.md` ("The Padrón et al. 2025 comparator");
- lead rulings S1 and S3;
- round-3 ruling (D3 approved, built from the paper);
- the lead's ruling on review finding F2 (`docs/preregistration/reviews/sonde_r3_codepin07_review_20261208.md`):
  the authors' code is the comparator of record. The paper names it (Sect. 2.2: "Source code and implementations of
  the deep-learning models we employ are publicly available in the PyTorch Forecasting documentation"), so both
  models are PyTorch Forecasting's own classes, run directly (option (a)).

**What it is built from.**
- The paper and its supplement give the architecture, the recipe and the Table S2 tuned values, used as facts.
- No code from the authors' deposit (doi:10.3929/ethz-b-000718530) was copied or consulted for this module, because of
  the licence conflict.
- **PyTorch Forecasting** 1.8.0, MIT licence (`docs/licenses.md`), installed in `sentinel_nh`.
  - Imported read-only through the same `sys.path` bridge as NeuralHydrology. `sentinel2` keeps its own packages
    first.
  - Its classes are constructed directly, without a `TimeSeriesDataSet`.
- **TFT:** the library's `TemporalFusionTransformer` (Table S2: "hyperparameter names agree with the PyTorch
  Forecasting documentation").
  - Only `transform_output` is overridden, to the identity: targets are already standardised by the shared
    interface, so the class needs no fitted target normaliser.
- **RNNED:** the library's `RecurrentNetwork` (`models/rnn/_rnn.py`) with cell "LSTM".
  - It is the class itself: no subclass, and no method overridden.
  - :func:`rnn_library` checks that the package is version 1.8.0 and comes from `sentinel_nh`.

**Paper facts used.**
- **TFT (Table S2):**
  - hidden_size 60, hidden_continuous_size 12, lstm_layers 2, attention_head_size 1;
  - dropout 0.222, learning_rate 0.0033, gradient_clip_val 0.204.
- **RNNED:**
  - Table S2: hidden_size 116, rnn_layers 1, dropout 0.276, gradient_clip_val 0.144. The learning rate is not
    reported.
  - Sect. 2.2: loss MAE "because QL is not supported in the source code".
  - Sect. 3.1: 60,900 parameters. This class with 13 real inputs, hidden size 116 and 1 layer has exactly 60,901
    (LSTM 4·116·(13 + 116) + 8·116, plus Linear(116 → 1); tested). So the paper's RNNED is this class.
- **Training:**
  - batches of 64 encoder–decoder chains, 30 batches per epoch;
  - at most 200 epochs, stopping after 60 epochs without improvement;
  - 10 seeds.
- **Outputs:** the TFT is trained on the average quantile loss of q2, q10, q25, q50, q75, q90 and q98.
- **Inputs:**
  - encoder: water temperature, air temperature, precipitation, sunshine fraction and the date index DI (64 d);
  - decoder: forecast meteorology and DI (32 d);
  - DI is one sine of the week of year, shifted by one month (Sect. 2.3, Eq. 1);
  - statics: catchment and station descriptors, and the long-term water-temperature mean and sd.

**The RNNED as the library runs it.** File:line references are to `pytorch_forecasting/` 1.8.0.
- **One LSTM** serves the encoder and the decoder (`models/rnn/_rnn.py:160-170`). A Linear(116 → 1) follows it
  (`:173-176`).
  - `dropout` acts only between stacked layers (`:168`), so it is inactive at the paper's 1 layer.
- **The input vector** at every step is the reals in `x_reals` order, then the HUC embedding (`:234-269`).
  - Statics and the embedding therefore enter at every encoder and decoder step.
  - The target column holds the previous hour's target: the class shifts it by one step.
- **Encoder** (`:271-282`). The shift uses up the first hour.
  - The LSTM runs over encoder hours 1 … 335 (0-based; hour 335 ends at the issue time), with the target of hours
    0 … 334.
  - The covariates of hour 0 never enter the model (tested).
- **Decoder** (`:299-376`). It starts from the encoder's final (h, c).
  - Step k (lead k + 1 h) reads the decoder covariates of its hour and the target of the hour before. At step 0
    that is the last hindcast hour.
  - **Training** (`self.training`): `decode_all` runs the 72 steps at once on the observed target (teacher forcing).
  - **Evaluation:** `decode_autoregressive` (`models/base/_base_model.py:2475-2623`) runs one step at a time. It
    overwrites the target column with its own previous prediction.
  - At evaluation the wrapper also puts NaN in the decoder's target column, so no forecast-hour target reaches the
    class. Tested: the outputs stay finite and unchanged.
- **Target transform.** `output_transformer` is the library's `TorchNormalizer(method="identity", center=False)`, and
  `target_scale` is (0, 1) per row.
  - `transform_output` then computes prediction × 1 + 0, an exact identity.
  - The autoregressive re-normalisation (`_base_model.py:2404-2473`) computes (y − 0) / 1, also an exact identity.
  - `from_dataset` puts the dataset's target normaliser in this slot. The targets here are already standardised
    (D-P3).
- **Device.** Lightning updates its device record only in its own `.to()`; `forward` syncs it, as for the TFT.
- An independent unroll of the same weights reproduces both modes (tested).

**Variable mapping** (:meth:`PadronRNNED.library_input`). The class has two requirements:
- the encoder and decoder covariates must be the same, apart from the target and its lags (`_rnn.py:143-149`);
- the target must be an encoder real (`:150-153`).

The shared interface has disjoint encoder and decoder channels, so they are mapped as follows:
- `x_reals` = statics (n_static + 3V) ‖ encoder channels (n_enc) ‖ decoder channels (n_dec) ‖ target.
- `static_reals` = the statics; `static_categoricals` = ["huc"], with the TFT's embedding size.
- `time_varying_reals_decoder` = encoder channels ‖ decoder channels.
- `time_varying_reals_encoder` = the same ‖ target.
- So every channel is a known real in both periods, and is 0 where it does not exist:
  - encoder-only channels (the 16 hourly hindcast channels and the day's non-per-variable daily inputs) are 0 over
    the 72 decoder hours;
  - decoder-only channels (`fc_h`, the lead day's NWP fields and flags, `x_fdet`) are 0 over the 336 encoder hours.
- The TFT receives the same zero padding in `x_cont`, but its variable selection drops the padded columns. Here they
  enter the LSTM as zeros, which add nothing to its gates.
- **Target:** `bt["yh_path"]`, in the standardisation of `yh` (each hour on its own hour × month reference
  climatology).
  - **`PATH_BEFORE` = 336:** the 336 encoder hours, then the 72 decoder hours. The class reads nothing earlier.
  - The target column of encoder hour j holds `yh_path` index j, and that of decoder hour k (lead k + 1 h) holds
    index 336 + k. The class then shifts both by one hour.
  - The driver must set `hxt.path_before = PATH_BEFORE` for this arm.
- **Missing target hours.** In the library's own pipeline the class never sees a NaN:
  - `TimeSeriesDataSet` refuses non-finite values ("NA values are not allowed";
    `data/timeseries/_timeseries.py:96-145`);
  - with `allow_missing_timesteps` it fills missing hours by forward fill, its default when `constant_fill_strategy`
    is unset (`:2138-2189`).

  So the input target path is forward-filled within the window, and hours before the first finite value take 0 (the
  reference climatology). A path with no finite value is all 0, so a blanked variable carries no signal. The loss
  counts hours with a finite target only (D-P12).

**Loss** (:meth:`PadronRNNED.own_loss`). The library's `MAE.loss`, |ŷ − y| (`metrics/point.py:102-113`), averaged
over the decoder hours that have a finite target.
- It covers all 72 decoder hours, not only the 5 scored leads: the library's loss covers every decoder step, and at
  inference each prediction is the next step's input.
- With every target finite it equals the library's `MAE()` value, whose "mean" reduction divides the summed error by
  B × 72 (`metrics/base_metrics/_base_metrics.py:947-981`). Tested.
- Training scores the teacher-forced output. The early-stopping loss (`model.eval()`) scores the autoregressive
  output, as the library's validation step does.
- A batch with no finite target gives 0.

**Quantiles** (:meth:`PadronRNNED.own_quantiles`): the MAE point forecast at the 5 scored leads, on all 19 levels,
as (B, 5, 1, 19). It is a point forecast, so its CRPS equals its absolute error: 2 × the mean pinball loss over the
symmetric 19-level grid is exactly |y − ŷ| (tested).

**Optimiser and learning rate: the library defaults for `RecurrentNetwork`**, which passes them on unchanged.
- `BaseModel.__init__` (`models/base/_base_model.py:473-490`) sets optimizer "adam", learning_rate 1e-3 and
  weight_decay 0.
- `configure_optimizers` (`:1369-1525`) builds `torch.optim.Adam(lr=1e-3, weight_decay=0)`, with torch's betas
  (0.9, 0.999) and eps 1e-8.
- It also adds a ReduceLROnPlateau on val_loss: patience 1000 epochs, cooldown 1000, factor 1/2, minimum lr 1e-5.
  That cannot fire within ≤ 200 epochs, so the shared loop, which has no scheduler, is equivalent (tested).
- gradient_clip_val 0.144 is Lightning's default norm clipping, `clip_grad_norm_(…, 0.144)`, as in the shared loop.
- Full fp32, the library default.

**No probabilistic RNNED.** D-P5 is withdrawn.
- 1.8.0 refuses QuantileLoss for this class (`_rnn.py:177-179`; tested).
- The class is tagged point-only (`_rnn_pkg.py`, `info:pred_type` ["point"]).
- A distribution loss builds and trains, but the class's autoregressive inference fails on it: `output_to_prediction`
  samples from the un-rescaled parameters (`_base_model.py:2454`).
- A probabilistic RNNED would need a modified class. That is the lead's decision.

**Deviations** (every one; the route file limits adaptation to the data interface). D-P5 and D-P6 were withdrawn on
2026-12-08 (F2), and their numbers are not reused.
- **D-P1 Resolution and horizon.** Hourly, not daily.
  - Encoder: the shared 336-h hourly hindcast window (14 d), not 64 d. Daily inputs older than those 14 days are
    not seen (an attention window of 1,536 hourly steps was not adopted). The RNNED's LSTM runs 335 encoder steps
    (the class's shift).
  - Decoder: 72 h, not 32 d.
  - Scored output: the five lead hours (6, 12, 24, 48, 72 h) of the 72-step decoder, as for every comparator.
  - Loss: the TFT's quantile loss is on those five lead hours. The RNNED's MAE is on all 72 decoder hours with a
    finite target.
- **D-P2 Inputs.** The shared information set (amendment §2.8):
  - Encoder hours carry the 16 hourly hindcast channels: 7 co-located variables (the target included), their
    observed flags, and hour of day. Each hour also carries its day's daily inputs that are not per-variable
    (gridMET lag-1 weather and the other stamped daily channels after the 3·V per-variable block).
  - The stamped per-variable daily channels (anomaly, site level, observed flag of each of the V daily variables;
    F-03 blanking kept) enter for day d only, as static covariates. Reason, measured in the GPU smoke run before any
    fit: with all 3·V + 16 channels as time-varying inputs the TFT's per-variable GRNs over 336 hours ran out of
    memory on the 11 GB cards at the paper's batch of 64. The hourly channels carry the 14-day history of the hourly
    variables. The RNNED uses the same interface, so the two Padrón models see the same channels.
  - Decoder hours carry:
    - the 8 §5.3 hourly forcing channels from the GEFSv12 c00 product;
    - that lead day's NWP fields and availability flags;
    - the deterministic daily inputs: clear-sky shortwave, day length, and day-of-year sin/cos.
  - **Date index (F15).** The paper's DI is one sine of the week of year, shifted by one month (Sect. 2.3, Eq. 1).
    No DI is used here. Day-of-year sin/cos (decoder: `x_fdet`; encoder: among the daily inputs) and hour-of-day
    sin/cos take its place.
  - Statics are the stamped static vector, day d's per-variable daily channels, and the HUC as a categorical:
    - TFT: a static categorical with the library's default embedding size;
    - RNNED: the same, as the class's `static_reals` and `static_categoricals`.
  - Glacier fraction and Swiss station coordinates have no counterpart.
- **D-P3 Target normalisation.** The shared standardisation by the target hour's reference-window climatology,
  instead of the long-term mean and sd. Both classes get it already applied: the TFT through its identity
  `transform_output`, the RNNED through the library's identity normaliser.
- **D-P4 Outputs.**
  - TFT: 19 levels, 0.05…0.95, instead of 7 (route file: "quantile outputs mapped to 19 levels"). The output layer
    has 19 units. Quantiles are sorted at prediction (monotone rearrangement).
  - RNNED: a point model, as in the paper. Its MAE point forecast is placed on all 19 levels, so its CRPS is its
    absolute error.
- **D-P7 Forcing.** GEFSv12 c00 (one member) instead of 51 ECMWF members, so no member pooling. Training uses the
  shared two-stage forcing schedule: perfect prog, then a fine-tune on archived forecasts at lr / 3.
- **D-P8 Early stopping** on the shared 15 % early-stopping basin groups, not on 23 validation forecasts of 2021. P1
  scores a fixed 5,000-row subsample each epoch (its epochs are 30 batches); P2 uses the shared 30,000.
- **D-P9 Seeds:** 3 final seeds, as for every comparator, not 10.
- **D-P10 Configurations (tuning parity: 2).** P1 and P2 use the same architecture for each model.
  - P1 = Table S2 with the paper's schedule.
  - P2 = Table S2 with the shared schedule of the other network references. This answers an undertraining objection:
    the paper's schedule draws ≤ 384,000 chains, below one pass over our rows.
  - Optimiser for both: Adam (weight decay 0), the library default.
  - Learning rate: the TFT uses Table S2's; the RNNED uses the library default, 1e-3, because the paper does not
    report it.
  - Full fp32, as the library default.
- **D-P11 RNNED variable lists.**
  - The paper's dataset can hold one variable in both periods, e.g. air temperature, observed in the encoder and
    forecast in the decoder. Here the encoder and decoder channels are disjoint and zero-padded (variable mapping
    above).
  - So the LSTM reads n_static + 3V + n_enc + n_dec + 1 reals plus the HUC embedding, not the 13 inputs implied by
    the paper's 60,900 parameters (13 is the only input count that gives ≈ 60,900). It has more parameters: each
    input adds 4 × 116 weights.
  - The target's own past enters in the `yh` standardisation (`yh_path`), as the class requires. The TFT sees the
    target only among the hourly hindcast channels.
- **D-P12 Missing target hours (RNNED).**
  - The input target path is forward-filled, and hours before its first finite value are 0.
  - The loss counts observed hours only. The library would also score forward-filled decoder hours, because its
    dataset cannot tell them apart from observed ones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from .nets_hx import LEAD_STEPS

NH_SITE = Path("/home/bcheng/miniconda3/envs/sentinel_nh/lib/python3.11/site-packages")
PF_VERSION = "1.8.0"                       # pytorch-forecasting, as installed in sentinel_nh (checked by rnn_library)
TAUS = [round(0.05 * k, 2) for k in range(1, 20)]
ENC_HOURS = 336
DEC_HOURS = 72
PATH_BEFORE = ENC_HOURS                    # yh_path hindcast hours the RNNED reads: its 336 encoder hours
CELL_TYPE = "LSTM"                         # the paper's LSTM encoder–decoder; also the class default
TARGET_NAME = "target"                     # the target's name in the RNNED's variable lists

TABLE_S2 = {
    "tft": {"hidden_size": 60, "hidden_continuous_size": 12, "lstm_layers": 2, "attention_head_size": 1,
            "dropout": 0.222, "learning_rate": 0.0033, "gradient_clip_val": 0.204},
    "rnned": {"hidden_size": 116, "rnn_layers": 1, "dropout": 0.276, "gradient_clip_val": 0.144},
}
# RecurrentNetwork's optimiser defaults in 1.8.0 (BaseModel.__init__; checked against the class in the tests)
RNN_LIBRARY_DEFAULTS = {"optimizer": "adam", "learning_rate": 1e-3, "weight_decay": 0.0}
PAPER_SCHEDULE = {"batch": 64, "epoch_rows": 64 * 30, "max_epochs": 200, "patience": 60,
                  "stage2_max_epochs": 67, "stage2_patience": 45,     # stage 2: max / 3, patience × 3/4 (as shared)
                  "es_max_samples": 5000}                           # a small validation set, as the paper's (D-P8)
SHARED_SCHEDULE: dict = {}                                               # the HXTrainConfig defaults
_COMMON = {"optimizer": "adam", "weight_decay": 0.0, "amp": False}


def _tft_kw():
    t = TABLE_S2["tft"]
    return {k: t[k] for k in ("hidden_size", "hidden_continuous_size", "lstm_layers", "attention_head_size",
                              "dropout")}


def _rnned_kw():
    r = TABLE_S2["rnned"]
    return {k: r[k] for k in ("hidden_size", "rnn_layers", "dropout")}


CONFIGS = {
    "padron_tft": {
        "P1": {"model": _tft_kw(), "train": {**PAPER_SCHEDULE, **_COMMON, "lr": TABLE_S2["tft"]["learning_rate"],
                                             "clip": TABLE_S2["tft"]["gradient_clip_val"]}},
        "P2": {"model": _tft_kw(), "train": {**SHARED_SCHEDULE, **_COMMON, "lr": TABLE_S2["tft"]["learning_rate"],
                                             "clip": TABLE_S2["tft"]["gradient_clip_val"]}},
    },
    "padron_rnned": {
        "P1": {"model": _rnned_kw(),
               "train": {**PAPER_SCHEDULE, **_COMMON, "lr": RNN_LIBRARY_DEFAULTS["learning_rate"],
                         "clip": TABLE_S2["rnned"]["gradient_clip_val"]}},
        "P2": {"model": _rnned_kw(),
               "train": {**SHARED_SCHEDULE, **_COMMON, "lr": RNN_LIBRARY_DEFAULTS["learning_rate"],
                         "clip": TABLE_S2["rnned"]["gradient_clip_val"]}},
    },
}


def library():
    """The PyTorch Forecasting classes, through the sentinel_nh bridge (appended: sentinel2 packages come first)."""
    if str(NH_SITE) not in sys.path:
        sys.path.append(str(NH_SITE))
    import pytorch_forecasting
    from pytorch_forecasting.metrics import QuantileLoss
    from pytorch_forecasting.models.temporal_fusion_transformer import TemporalFusionTransformer
    return pytorch_forecasting, TemporalFusionTransformer, QuantileLoss


def rnn_library():
    """(RecurrentNetwork, MAE, TorchNormalizer) through the same bridge, after checking that the package is the pinned
    one: version 1.8.0, from `sentinel_nh`."""
    pf, _, _ = library()
    where = Path(pf.__file__).resolve()
    if pf.__version__ != PF_VERSION or not where.is_relative_to(NH_SITE.resolve()):
        raise ImportError(f"pytorch_forecasting {pf.__version__} at {where}; "
                          f"the RNNED pins {PF_VERSION} from {NH_SITE}")
    from pytorch_forecasting.data.encoders import TorchNormalizer
    from pytorch_forecasting.metrics import MAE
    from pytorch_forecasting.models.rnn import RecurrentNetwork
    return RecurrentNetwork, MAE, TorchNormalizer


def embedding_size(n: int) -> int:
    """PyTorch Forecasting's default categorical embedding size (its documented rule of thumb)."""
    return min(round(1.6 * n ** 0.56), 100)


def interface(bt: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(encoder (B, 336, 16 + n_dyn − 3V), decoder (B, 72, 8 + F2 + 4), statics (B, n_static + 3V), huc (B,)) from
    a shared torch batch (V = ``bt["v_daily"]``, the number of daily variables). Encoder hour j of day ti − 13 + j // 24
    carries that day's non-per-variable daily inputs (x_dyn rows ti − 13 … ti, aligned with the stamped 336-h window);
    day ti's per-variable daily channels join the statics; decoder hour k (lead k + 1 h) carries lead day k // 24."""
    xh, xd = bt["x_hourly"].float(), bt["x_dyn"].float()
    if xh.shape[1] != ENC_HOURS:
        raise ValueError(f"hourly hindcast has {xh.shape[1]} hours, expected {ENC_HOURS}")
    v3 = 3 * int(bt["v_daily"])
    days = torch.repeat_interleave(xd[:, -ENC_HOURS // 24:, v3:], 24, dim=1)
    enc = torch.cat([xh, days], -1)
    lead_day = torch.arange(DEC_HOURS, device=xh.device) // 24
    nwp = bt["nwp_x"][0].float()[:, lead_day]
    fdet = bt["x_fdet"].float()[:, lead_day]
    dec = torch.cat([bt["fc_h"].float(), nwp, fdet], -1)
    return enc, dec, torch.cat([bt["x_static"].float(), xd[:, -1, :v3]], -1), bt["huc"].long()


class PadronTFT(nn.Module):
    """The library TFT on the shared interface; outputs {"qh": (B, 5, 1, 19)} at the scored lead hours."""

    sort_at_eval = True

    def __init__(self, n_enc: int, n_dec: int, n_static: int, n_huc: int, *, hidden_size: int = 60,
                 hidden_continuous_size: int = 12, lstm_layers: int = 2, attention_head_size: int = 1,
                 dropout: float = 0.222):
        super().__init__()
        _, TFT, QuantileLoss = library()

        class _TFT(TFT):
            def transform_output(self, prediction, target_scale, loss=None):   # targets are pre-standardised
                return prediction

        self.enc_names = [f"enc{i:03d}" for i in range(n_enc)]
        self.dec_names = [f"dec{i:03d}" for i in range(n_dec)]
        self.stat_names = [f"stat{i:03d}" for i in range(n_static)]
        self.n_enc, self.n_dec, self.n_static = n_enc, n_dec, n_static
        self.tft = _TFT(hidden_size=hidden_size, lstm_layers=lstm_layers, dropout=dropout, output_size=len(TAUS),
                        loss=QuantileLoss(quantiles=TAUS), attention_head_size=attention_head_size,
                        max_encoder_length=ENC_HOURS, static_categoricals=["huc"], static_reals=self.stat_names,
                        time_varying_categoricals_encoder=[], time_varying_categoricals_decoder=[],
                        categorical_groups={}, time_varying_reals_encoder=self.enc_names,
                        time_varying_reals_decoder=self.dec_names,
                        x_reals=self.stat_names + self.enc_names + self.dec_names, x_categoricals=["huc"],
                        hidden_continuous_size=hidden_continuous_size, hidden_continuous_sizes={},
                        embedding_sizes={"huc": (n_huc, embedding_size(n_huc))}, embedding_paddings=[],
                        embedding_labels={})

    def forward(self, bt: dict) -> dict:
        enc, dec, st, huc = interface(bt)
        if self.tft.device != enc.device:          # Lightning updates its device record only in its own .to()
            self.tft.to(enc.device)                # (the attention mask is built on that device)
        B = enc.shape[0]
        s_e = st[:, None].expand(B, ENC_HOURS, self.n_static)
        s_d = st[:, None].expand(B, DEC_HOURS, self.n_static)
        x = {"encoder_cont": torch.cat([s_e, enc, enc.new_zeros(B, ENC_HOURS, self.n_dec)], -1),
             "decoder_cont": torch.cat([s_d, dec.new_zeros(B, DEC_HOURS, self.n_enc), dec], -1),
             "encoder_cat": huc[:, None, None].expand(B, ENC_HOURS, 1),
             "decoder_cat": huc[:, None, None].expand(B, DEC_HOURS, 1),
             "encoder_lengths": torch.full((B,), ENC_HOURS, dtype=torch.long, device=enc.device),
             "decoder_lengths": torch.full((B,), DEC_HOURS, dtype=torch.long, device=enc.device),
             "target_scale": enc.new_zeros(B, 2)}
        q = self.tft(x)["prediction"][:, LEAD_STEPS]                                   # (B, 5, 19)
        if not self.training and self.sort_at_eval:
            q = q.sort(dim=-1).values
        return {"qh": q[:, :, None, :]}


def _ffill(p: torch.Tensor) -> torch.Tensor:
    """Forward fill along dim 1, as the library's dataset fills missing time steps; 0 before the first finite value."""
    ok = torch.isfinite(p)
    t = torch.arange(p.shape[1], device=p.device).expand_as(p)
    last = torch.where(ok, t, torch.full_like(t, -1)).cummax(1).values                   # last finite hour so far
    v = torch.gather(torch.where(ok, p, torch.zeros_like(p)), 1, last.clamp(min=0))
    return torch.where(last >= 0, v, torch.zeros_like(v))


class PadronRNNED(nn.Module):
    """PyTorch Forecasting's ``RecurrentNetwork`` (``self.net``: the class itself, no method overridden) on the shared
    interface. ``forward`` returns the class's own prediction, {"prediction": (B, 72, 1)} over the decoder hours
    (leads 1 … 72 h); the shared loop then calls :meth:`own_loss` and :meth:`own_quantiles`. See the module
    docstring for the variable mapping, the missing-target rule and the library behaviour relied on."""

    def __init__(self, n_enc: int, n_dec: int, n_static: int, n_huc: int, *, hidden_size: int = 116,
                 rnn_layers: int = 1, dropout: float = 0.276):
        super().__init__()
        RecurrentNetwork, _, TorchNormalizer = rnn_library()
        self.enc_names = [f"enc{i:03d}" for i in range(n_enc)]
        self.dec_names = [f"dec{i:03d}" for i in range(n_dec)]
        self.stat_names = [f"stat{i:03d}" for i in range(n_static)]
        self.n_enc, self.n_dec, self.n_static = n_enc, n_dec, n_static
        known = self.enc_names + self.dec_names                  # every channel is a known real in both periods
        self.net = RecurrentNetwork(
            cell_type=CELL_TYPE, hidden_size=hidden_size, rnn_layers=rnn_layers, dropout=dropout,
            target=TARGET_NAME, static_categoricals=["huc"], static_reals=self.stat_names,
            time_varying_categoricals_encoder=[], time_varying_categoricals_decoder=[], categorical_groups={},
            time_varying_reals_encoder=known + [TARGET_NAME], time_varying_reals_decoder=known,
            x_reals=self.stat_names + known + [TARGET_NAME], x_categoricals=["huc"],
            embedding_sizes={"huc": (n_huc, embedding_size(n_huc))}, embedding_paddings=[], embedding_labels={},
            output_transformer=TorchNormalizer(method="identity", center=False))    # loss: the class default, MAE

    @staticmethod
    def target_path(bt: dict) -> torch.Tensor:
        """(B, PATH_BEFORE + 72) standardised target from ``bt["yh_path"]`` (NaN = missing): encoder hours
        (ti + 1)·24 − 336 … (ti + 1)·24 − 1, then decoder hours (leads 1 … 72 h). A longer path is cut to
        these."""
        if "yh_path" not in bt:
            raise KeyError("PadronRNNED needs batches with 'yh_path': set hxt.path_before = padron.PATH_BEFORE")
        p = bt["yh_path"]
        if p.dim() != 3 or p.shape[-1] != 1:
            raise ValueError(f"yh_path must be (B, before + 72, 1) for one target, got {tuple(p.shape)}")
        before = p.shape[1] - DEC_HOURS
        if before < PATH_BEFORE:
            raise ValueError(f"yh_path carries {before} hindcast hours, PadronRNNED needs {PATH_BEFORE}")
        return p[:, before - PATH_BEFORE:, 0].float()

    def library_input(self, bt: dict) -> dict:
        """The class's input dictionary (the ``x`` of its dataloader) from a shared torch batch. Target column:
        the forward-filled path; over the decoder hours the observed target in training (teacher forcing) and NaN
        at evaluation, where the class never reads it."""
        enc, dec, st, huc = interface(bt)
        B, dev = enc.shape[0], enc.device
        path = self.target_path(bt)
        if self.training:
            y = _ffill(path)
            y_enc, y_dec = y[:, :ENC_HOURS], y[:, ENC_HOURS:]
        else:
            y_enc = _ffill(path[:, :ENC_HOURS])
            y_dec = torch.full_like(path[:, ENC_HOURS:], float("nan"))
        enc_cont = torch.cat([st[:, None].expand(B, ENC_HOURS, self.n_static), enc,
                              enc.new_zeros(B, ENC_HOURS, self.n_dec), y_enc[..., None]], -1)
        dec_cont = torch.cat([st[:, None].expand(B, DEC_HOURS, self.n_static), dec.new_zeros(B, DEC_HOURS, self.n_enc),
                              dec, y_dec[..., None]], -1)
        return {"encoder_cont": enc_cont, "decoder_cont": dec_cont,
                "encoder_cat": huc[:, None, None].expand(B, ENC_HOURS, 1),
                "decoder_cat": huc[:, None, None].expand(B, DEC_HOURS, 1),
                "encoder_lengths": torch.full((B,), ENC_HOURS, dtype=torch.long, device=dev),
                "decoder_lengths": torch.full((B,), DEC_HOURS, dtype=torch.long, device=dev),
                "target_scale": enc.new_tensor([0.0, 1.0]).repeat(B, 1)}      # (center, scale) of the identity

    def forward(self, bt: dict) -> dict:
        x = self.library_input(bt)
        dev = x["encoder_cont"].device
        if self.net.device != dev:                 # Lightning updates its device record only in its own .to()
            self.net.to(dev)
        return {"prediction": self.net(x)["prediction"]}                          # (B, 72, 1)

    def own_loss(self, out: dict, bt: dict) -> torch.Tensor:
        """The library's MAE (``MAE.loss``, |ŷ − y|) averaged over the 72 decoder hours with a finite target."""
        y = self.target_path(bt)[:, PATH_BEFORE:]                                    # (B, 72): leads 1 … 72 h
        ok = torch.isfinite(y)
        err = self.net.loss.loss(out["prediction"], torch.where(ok, y, torch.zeros_like(y)))      # (B, 72)
        return torch.where(ok, err, torch.zeros_like(err)).sum() / ok.sum().clamp(min=1)

    def own_quantiles(self, out: dict) -> torch.Tensor:
        """(B, 5, 1, 19): the point forecast at the scored leads on every level (its CRPS is its absolute error)."""
        p = out["prediction"][:, LEAD_STEPS]                                          # (B, 5, 1)
        return p[..., None].expand(*p.shape, len(TAUS)).contiguous()


def n_inputs(sample: dict) -> tuple[int, int, int]:
    """(n_enc, n_dec, n_static) of the shared interface for a numpy or torch batch."""
    v3 = 3 * int(sample["v_daily"])
    n_enc = sample["x_hourly"].shape[-1] + sample["x_dyn"].shape[-1] - v3
    n_dec = sample["fc_h"].shape[-1] + sample["nwp_x"][0].shape[-1] + sample["x_fdet"].shape[-1]
    return n_enc, n_dec, sample["x_static"].shape[-1] + v3
