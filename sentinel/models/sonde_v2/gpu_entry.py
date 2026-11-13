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
* the free-memory test is derived from a measurement, not chosen: ``MEASURED_PEAK_MIB`` is the observed peak of
  the first SONDE-HF C1 step-1 process (one epoch; ``nvidia-smi`` by PID), a LOWER bound on the full run;
  ``GROWTH_FACTOR`` 1.3 is a judgement for a one-epoch observation, not a measurement; the allowance is their
  product rounded up to 100 MiB; the entry requires the allowance plus ``HEADROOM_MIB`` free, so that both this job
  and whatever already runs on the card keep ≥ ``HEADROOM_MIB`` between them. Worked checks (11,019 MiB cards):
  9,048 free passes (headroom 3,048); a 6,200 MiB neighbour (4,819 free) is refused; a 3,500 MiB neighbour
  (7,519 free) is accepted. The CV allowance is revised from the first COMPLETE run, not from this figure.

The trainer (:func:`train_v2.train`) checks ``torch.cuda.max_memory_reserved()`` after every epoch against the
allowance and stops with the figure — the epoch's checkpoint is already on disk at that point, so the stop costs
nothing — instead of discovering an overrun at CV.
"""

from __future__ import annotations

import math

MEASURED_PEAK_MIB = 4607          # SONDE-HF C1, step 1, process 1 (pid 3238145, GPU 3), 2026-11-12 08:16-08:19 EST
GROWTH_FACTOR = 1.3               # judgement for a one-epoch lower bound (not a measurement)
ALLOWANCE_MIB = int(math.ceil(MEASURED_PEAK_MIB * GROWTH_FACTOR / 100.0) * 100)   # 5989.1 → 6000
HEADROOM_MIB = 1500               # lead's standing rule for this workstream (2026-11-12): over BOTH jobs on the card
ENTRY_FREE_MIB = ALLOWANCE_MIB + HEADROOM_MIB                                        # 7500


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
        f"{headroom_mib}; measured peak {MEASURED_PEAK_MIB} MiB × {GROWTH_FACTOR})")
    return int(g)
