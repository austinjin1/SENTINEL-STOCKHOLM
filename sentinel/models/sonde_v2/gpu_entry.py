# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Card entry for the network and Chronos phases of the v2 drivers (deviations follow-up 02, 2026-11-12).

The drivers used to lock a card BEFORE their CPU build (cube, product, tensors; ~8 min for step 1) and asked the
shared helper for ``10000`` MiB free of 11,019 — an essentially empty card, 2.2× the measured need. On a shared
machine the card was taken by another user's scheduler during the build three times in one morning. This module
fixes both halves and changes nothing about what is computed:

* the drivers call :func:`acquire_card` AFTER the CPU build, immediately before the first CUDA use, and the acquire
  does not wait: no card passing the three tests (permitted list, no other user's compute process, free memory)
  → :class:`NoCardError`, never a silent poll;
* the free-memory test is derived from measurements, not chosen (follow-up 03, lead ruling of 2026-11-13):
  ``TRAINING_PEAK_MIB`` is the peak reserved by the first complete SONDE-HF C1 step-1 process during training
  (process 4, pid 3377664, GPU 0, 2026-11-12; flat over epochs 2-11, +2 MiB; process 1's epoch 1: 4,607) and
  ``PREDICTION_PEAK_MIB`` the peak of the authorised re-prediction of its 272,439 held-out rows at the training
  batch size (process 5, pid 3497933, GPU 0, 2026-11-13; before the batch-size fix the same pass peaked at
  ``PREDICTION_PEAK_BS1024_MIB``). ``MEASURED_PEAK_MIB`` = the larger: training sets the process peak.
  ``GROWTH_FACTOR`` 1.1 is a judgement, not a measurement, about ONE thing: the figure comes from one configuration
  (C1, step 1), and the allowance has to survive CV, where the site count differs and the allocator history is not
  the same; batch memory itself does not depend on the site count. The allowance is the product rounded up to
  100 MiB; the entry requires the allowance plus ``HEADROOM_MIB`` free, so that both this job and whatever already
  runs on the card keep ≥ ``HEADROOM_MIB`` between them. Worked checks (11,019 MiB cards): an empty card passes
  with 4,414 MiB of headroom; 9,048 free passes (2,448 headroom); a neighbour of up to 4,419 MiB is admitted, one of
  6,200 MiB (the other user's steady jobs) is refused. Revised from the first complete CV run (its
  ``peak_reserved_mib`` history), downward or upward from a number, never from a guess.

Both phases check ``torch.cuda.max_memory_reserved()`` against the allowance: :func:`train_v2.train` after every
epoch (the epoch's checkpoint is already on disk, so the stop costs nothing) and :func:`train_v2.predict` after its
pass (a prediction is recomputable). A check inside the training loop alone misses the phase that set the peak.
"""

from __future__ import annotations

import math

TRAINING_PEAK_MIB = 4609          # process 4 training, epochs 2-11 (process 1, epoch 1: 4607)
PREDICTION_PEAK_MIB = 2461        # process 5 re-prediction at the training batch size (256)
PREDICTION_PEAK_BS1024_MIB = 8167 # process 4 prediction at bs 1024 (the superseded default): recorded, not used
MEASURED_PEAK_MIB = max(TRAINING_PEAK_MIB, PREDICTION_PEAK_MIB)                     # 4609: training sets the peak
GROWTH_FACTOR = 1.1               # judgement: one configuration measured; CV differs in site count and history
ALLOWANCE_MIB = int(math.ceil(MEASURED_PEAK_MIB * GROWTH_FACTOR / 100.0) * 100)   # 5069.9 → 5100
HEADROOM_MIB = 1500               # lead's standing rule for this workstream (2026-11-12): over BOTH jobs on the card
ENTRY_FREE_MIB = ALLOWANCE_MIB + HEADROOM_MIB                                        # 6600


class NoCardError(RuntimeError):
    """No permitted card passes the entry tests now. The driver stops and reports; it never waits."""


def entry_free_mib(allowance_mib: int = ALLOWANCE_MIB, headroom_mib: int = HEADROOM_MIB) -> int:
    return int(allowance_mib) + int(headroom_mib)


def accepts(free_mib: int, allowance_mib: int = ALLOWANCE_MIB, headroom_mib: int = HEADROOM_MIB) -> bool:
    """The memory half of the entry test: the card leaves ≥ ``headroom_mib`` after this job's allowance."""
    return int(free_mib) >= entry_free_mib(allowance_mib, headroom_mib)


def acquire_card(name: str, *, prefer: int = 0, allowance_mib: int = ALLOWANCE_MIB,
                 headroom_mib: int = HEADROOM_MIB, log=print) -> int:
    """Lock one permitted card (``SENTINEL_GPUS`` ∩ the lead's cap) that has no other user's compute process and
    ≥ allowance + headroom MiB free; set ``CUDA_VISIBLE_DEVICES``; cap this process at 2 CPU threads (shared-host
    rule); return the card index. Raises :class:`NoCardError` at once if no card passes. Call it only after the
    CPU build, immediately before the first CUDA use."""
    from sentinel.core import gpu as gpu_mod
    from sentinel.models.sonde import gpu_budget, runner

    need = entry_free_mib(allowance_mib, headroom_mib)
    if gpu_mod._held:
        raise RuntimeError("a GPU is already held by this process")
    allowed = gpu_budget.widen(need)                       # permitted list and MIN_FREE_MB := need
    if not allowed:
        raise NoCardError(f"{name}: no permitted card (SENTINEL_GPUS within the lead's cap is empty)")
    try:
        g = gpu_mod.acquire_gpu(name, prefer=prefer if prefer in allowed else allowed[0], wait=False,
                                min_free_mb=need)
    except RuntimeError as e:                              # "no free GPU among ..." or GpuStateUnknown
        raise NoCardError(f"{name}: no card among {list(allowed)} passes the entry tests now (need {need} MiB "
                          f"free = allowance {allowance_mib} + headroom {headroom_mib}, no other user's process, "
                          f"lock free): {e}") from e
    runner.limit_cpu_threads(2)
    log(f"[gpu_entry] {name}: GPU {g} (entry {need} MiB free = allowance {allowance_mib} + headroom "
        f"{headroom_mib}; measured peak {MEASURED_PEAK_MIB} MiB (training {TRAINING_PEAK_MIB}, prediction "
        f"{PREDICTION_PEAK_MIB}) × {GROWTH_FACTOR})")
    return int(g)
