# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""C1's launch-overhead fix (lead K1 ruling R2, 2026-12-07, ``hydromet_round3_k1_lead_ruling_20261207.md``):
CUDA graphs of the FROZEN air2stream integrators.

A C1 step is launch-bound: the frozen integrators (``sentinel.models.hydromet.physics.air2stream_simulate``,
``sentinel.hydromet_sota.physics.air2stream_q_simulate``) run a 730-step recursion of tiny element-wise kernels.
:func:`fast_integrators` makes :class:`~.a2s.DeltaA2S` call a ``torch.cuda.make_graphed_callables`` version of the
same frozen function inside a ``with`` block: its forward and its backward are each captured once per input shape and
then replayed as one graph launch each.

* **The frozen function is what is captured** (its code runs unchanged during capture). Its only host-side step, the
  conversion ``torch.as_tensor(np.asarray(doy, float), dtype=ta.dtype, device=ta.device)``, cannot be captured (a
  host-to-device copy); the wrapper performs exactly that conversion outside the graph and passes the on-device
  day-of-year tensor in. During capture only, the frozen module's ``np`` name resolves ``np.asarray`` of an on-device
  tensor to the tensor itself, so the frozen line becomes a no-op on identical values (integers, exact in float32).
* The replayed kernels are the eager kernels: the loss and the gradients equal the eager ones
  (``tests/test_hydromet_r3_fast.py``, ``scripts/eval/hydromet_r3_fast_equivalence.py``: rtol 1e-5, as ruled).
* The model, the encoder's attribute noise (eager, same random stream), the diel head and the loss are unchanged.
  Outside the block, without gradients (prediction), on the CPU, or with ``tw0``, the eager frozen function runs.

``torch.compile`` (the ruling's other option) cannot run on these cards: Triton 3.3's bundled ptxas (CUDA 12.4) emits
kernel images that driver 470.256 (CUDA 11.4) rejects ("device kernel image is invalid"), and the local CUDA 11.2
ptxas cannot parse Triton 3.3's PTX (2026-12-07, deviations entry 02).
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from ...models.hydromet import physics as PH
from .. import physics as PHQ
from . import a2s as M

_GRAPHED: dict = {}


class _NPShim:
    """The frozen module's ``np`` during capture: ``asarray`` of a torch tensor returns it; everything else is numpy."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def asarray(x, dtype=None, *args, **kw):
        if isinstance(x, torch.Tensor):
            return x
        return np.asarray(x, dtype, *args, **kw)


def _doy_tensor(doy, ta: torch.Tensor) -> torch.Tensor:
    """Exactly the frozen functions' own conversion, done outside the graph."""
    return torch.as_tensor(np.asarray(doy, float), dtype=ta.dtype, device=ta.device)


def _graphed(name: str, ta, theta, params):
    key = (name, tuple(ta.shape), str(ta.device))
    if key in _GRAPHED:
        return _GRAPHED[key]
    if name == "a2s":
        keys, mod = PH.A2S_PARAMS, PH

        def core(ta_, doy_, *ps):
            return PH.air2stream_simulate(ta_, doy_, dict(zip(keys, ps)))

        sample = (ta.detach().clone(), torch.full((ta.shape[1],), 100.0, dtype=ta.dtype, device=ta.device))
    else:
        keys, mod = PHQ.Q_PARAMS, PHQ

        def core(ta_, th_, doy_, *ps):
            return PHQ.air2stream_q_simulate(ta_, th_, doy_, dict(zip(keys, ps)))

        sample = (ta.detach().clone(), theta.detach().clone(),
                  torch.full((ta.shape[1],), 100.0, dtype=ta.dtype, device=ta.device))
    sample = sample + tuple(params[k].detach().clone().requires_grad_(True) for k in keys)
    old = mod.np
    mod.np = _NPShim()
    try:
        g = torch.cuda.make_graphed_callables(core, sample)
    finally:
        mod.np = old
    _GRAPHED[key] = (g, keys)
    return _GRAPHED[key]


def _fast_a2s(ta, doy, params, tw0=None):
    if tw0 is not None or not ta.is_cuda or not torch.is_grad_enabled():
        return PH.air2stream_simulate(ta, doy, params, tw0)
    g, keys = _graphed("a2s", ta, None, params)
    return g(ta, _doy_tensor(doy, ta), *(params[k] for k in keys))


def _fast_a2s_q(ta, theta, doy, params, tw0=None):
    if tw0 is not None or not ta.is_cuda or not torch.is_grad_enabled():
        return PHQ.air2stream_q_simulate(ta, theta, doy, params, tw0)
    g, keys = _graphed("a2s_q", ta, theta, params)
    return g(ta, theta, _doy_tensor(doy, ta), *(params[k] for k in keys))


@contextlib.contextmanager
def fast_integrators(enabled: bool = True):
    """Inside the block, :class:`~.a2s.DeltaA2S` integrates through the graphed frozen functions; outside, eager."""
    if not enabled:
        yield
        return
    old = (M.air2stream_simulate, M.air2stream_q_simulate)
    M.air2stream_simulate, M.air2stream_q_simulate = _fast_a2s, _fast_a2s_q
    try:
        yield
    finally:
        M.air2stream_simulate, M.air2stream_q_simulate = old
