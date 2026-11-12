# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""GPU budget enforcement: at most the GPUs listed in SENTINEL_GPUS (default 0-4) are used.

Each job takes an exclusive ``flock`` on one GPU's lock file and keeps it until the process
exits, so concurrent jobs from different workstreams can never oversubscribe the budget.

Usage as a wrapper (preferred for long training runs)::

    python -m sentinel.core.gpu --name sensor_pretrain -- python scripts/train_sensor.py ...

or in-process::

    from sentinel.core.gpu import acquire_gpu
    gpu = acquire_gpu("sensor_pretrain")   # sets CUDA_VISIBLE_DEVICES

The host is shared with processes outside SENTINEL that do not take these locks, so a GPU is
only handed out when it also has at least ``min_free_mb`` of physically free memory
(``--min-free-mb``; default ``SENTINEL_GPU_MIN_FREE_MB`` or 3000). Otherwise the lock is
released again and the job keeps waiting.

The memory figure alone is not enough and is never treated as the protection (project rule of
2026-11-12): a card with another user's small job can have plenty free. A card carrying a
compute process of another user is therefore released again and skipped, with the reason
logged, and every job still names an explicit permitted list in ``SENTINEL_GPUS``. A list that
lies entirely outside the lead's cap is refused rather than widened to the cap.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from . import paths

_LOCK_DIR = paths.RUNS_ROOT / ".gpu_locks"


def _parse(txt: str) -> list[int]:
    return [int(g) for g in txt.replace(" ", "").split(",") if g.strip()]


# Hard cap set by the project lead (file .gpu_locks/ALLOWED, e.g. "0,1"); a job's own
# SENTINEL_GPUS can only narrow it. A job whose list lies entirely outside the cap is REFUSED: it is never
# widened to the whole cap, because a job that asks for one card must not be handed nine.
_CAP_FILE = _LOCK_DIR / "ALLOWED"
_CAP = _parse(_CAP_FILE.read_text()) if _CAP_FILE.exists() else [0, 1, 2, 3, 4]
REQUESTED = _parse(os.environ.get("SENTINEL_GPUS", ",".join(map(str, _CAP))))
ALLOWED = [g for g in REQUESTED if g in _CAP]
MIN_FREE_MB = int(os.environ.get("SENTINEL_GPU_MIN_FREE_MB", "3000"))
_held = []  # keep file objects alive for the life of the process


class GpuStateUnknown(RuntimeError):
    """The GPU state could not be read, so no card may be handed out (fail closed, never fail open)."""


def check_allowed() -> list[int]:
    """The permitted GPUs of this process, or a refusal if the requested list lies outside the lead's cap."""
    if not ALLOWED:
        raise RuntimeError(f"SENTINEL_GPUS={REQUESTED} asks only for GPUs outside the lead's cap {_CAP} "
                           f"({_CAP_FILE}): refusing. A job that asks for a forbidden card is not widened to the "
                           "whole cap; narrow the request to a permitted card or ask the lead to change the cap.")
    return ALLOWED


def _try_lock(gpu: int, name: str):
    _LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(_LOCK_DIR / f"gpu{gpu}.lock", "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(f"{name} pid={os.getpid()} since={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    fh.flush()
    return fh


def free_mb() -> dict[int, int] | None:
    """Physically free memory per GPU (MiB) from nvidia-smi, or **None when it cannot be read**.

    ``None`` means "unknown" and an empty dict means "nvidia-smi answered and listed no GPU": the two are kept
    apart on purpose, because a caller that reads a failed query as "nothing in the way" turns a transient
    subprocess error into a card handed out with no check at all."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    res = {}
    for line in out.strip().splitlines():
        i, f = (x.strip() for x in line.split(","))
        res[int(i)] = int(f)
    return res


def _uuid_to_index() -> dict[str, int] | None:
    """{gpu uuid: index} from nvidia-smi, or None when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,gpu_uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    res = {}
    for line in out.strip().splitlines():
        i, u = (x.strip() for x in line.split(",", 1))
        res[u] = int(i)
    return res


def compute_pids() -> dict[int, list[int]] | None:
    """{gpu index: [pid]} of the compute processes nvidia-smi reports, or **None when it cannot be read**.

    ``None`` is "unknown" and ``{}`` is "nvidia-smi answered and no compute process is running". Callers must
    refuse to hand out a card on ``None`` — see :func:`acquire_gpu`."""
    idx = _uuid_to_index()
    if idx is None:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    res: dict[int, list[int]] = {}
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        u, pid = (x.strip() for x in line.split(",", 1))
        if u in idx and pid.isdigit():
            res.setdefault(idx[u], []).append(int(pid))
    return res


def _pid_uid(pid: int) -> int | None:
    """Owner uid of ``pid``, or ``None`` when the process has gone. Other errors propagate."""
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except (FileNotFoundError, ProcessLookupError):
        return None


def _pid_is_foreign(pid: int) -> bool:
    """Whether ``pid`` belongs to another user. A pid that has gone is **not** foreign: a process that vanishes
    between the nvidia-smi call and this check must not keep a card out of use. Any other error reading the
    process is treated as foreign, which is the cautious direction."""
    try:
        uid = _pid_uid(pid)
    except OSError:
        return True
    return uid is not None and uid != os.getuid()


def foreign_pids(gpu: int, pids: dict[int, list[int]] | None = None) -> list[int]:
    """Processes of other users on ``gpu``. This project's own processes are never listed: the exclusive lock
    already keeps SENTINEL jobs off each other's cards, and a job must be able to see its own memory.

    Raises :class:`GpuStateUnknown` when the process table cannot be read and none was supplied, so that an
    unreadable machine can never look like an empty one."""
    table = compute_pids() if pids is None else pids
    if table is None:
        raise GpuStateUnknown("the compute-process table cannot be read (nvidia-smi)")
    return sorted(p for p in table.get(gpu, []) if _pid_is_foreign(p))


def acquire_gpu(name: str, *, wait: bool = True, poll_s: float = 30.0, prefer: int | None = None,
                min_free_mb: int | None = None, refuse_foreign: bool = True) -> int:
    """Lock one allowed GPU with enough free memory, set CUDA_VISIBLE_DEVICES, return its index.

    A card is never handed out on the memory test alone (project rule of 2026-11-12): with ``refuse_foreign`` a
    card carrying another user's compute process is released again and the wait continues, and every rejection is
    logged once with its reason. The permitted list stays the primary protection.

    **If the GPU state cannot be read, no card is handed out.** Both queries are made before any card is
    considered and a failure of either refuses the whole pass — waiting when ``wait``, raising otherwise. The
    checks fail closed: a transient nvidia-smi error must not leave the flock as the only defence."""
    check_allowed()
    need = MIN_FREE_MB if min_free_mb is None else min_free_mb
    order = ALLOWED if prefer not in ALLOWED else [prefer] + [g for g in ALLOWED if g != prefer]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # match nvidia-smi indices
    said: dict[str, str] = {}

    def say(key, why: str) -> None:
        k = f"gpu{key}" if isinstance(key, int) else str(key)
        if said.get(k) != why:                      # once per card per reason, not once per poll
            said[k] = why
            where = f"GPU {key}" if isinstance(key, int) else "no card"
            print(f"[sentinel.gpu] {name}: {where} not taken — {why}", file=sys.stderr, flush=True)

    while True:
        free = free_mb() if need > 0 else {}
        pids = compute_pids() if refuse_foreign else {}
        unknown = [what for what, v in (("free memory", free), ("compute processes", pids)) if v is None]
        if unknown:
            why = ("the GPU state cannot be read (nvidia-smi: " + ", ".join(unknown) + "): refusing to hand out a "
                   "card, because an unreadable machine must not be treated as an empty one")
            if not wait:
                raise GpuStateUnknown(f"{name}: {why}")
            say("machine", why + "; waiting")
            time.sleep(poll_s)
            continue
        for g in order:
            if need > 0 and free.get(g, 0) < need:  # a GPU missing from the table is 0 MiB free, never "no check"
                say(g, f"{free.get(g, 0)} MiB free, {need} MiB needed")
                continue
            fh = _try_lock(g, name)
            if fh is None:
                say(g, "locked by another SENTINEL job")
                continue
            others = foreign_pids(g, pids) if refuse_foreign else []
            if others:
                fcntl.flock(fh, fcntl.LOCK_UN)      # release before waiting on: the card must stay available
                fh.close()
                say(g, f"{len(others)} compute process(es) of another user on it (pid {others}); "
                       f"{free.get(g, 0)} MiB free")
                continue
            _held.append(fh)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
            return g
        if not wait:
            raise RuntimeError(f"no free GPU among {ALLOWED}")
        time.sleep(poll_s)


def status() -> dict[int, str]:
    out = {}
    free, pids = free_mb(), compute_pids()
    unknown = [what for what, v in (("free memory", free), ("compute processes", pids)) if v is None]
    free, pids = (free or {}), (pids or {})         # status only reports; acquire_gpu is the one that refuses
    for g in ALLOWED:
        fh = _try_lock(g, "status-probe")
        if fh is None:
            p = _LOCK_DIR / f"gpu{g}.lock"
            out[g] = "busy: " + (p.read_text().strip() if p.exists() else "?")
        else:
            out[g] = "free"
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()
        if g in free:
            out[g] += f" ({free[g]} MiB physically free)"
        others = foreign_pids(g, pids)
        if others:
            out[g] += f" [another user's process: pid {others} — not available to this project]"
        if unknown:
            out[g] += f" [UNREADABLE: {', '.join(unknown)}; acquire_gpu would refuse to hand out any card]"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="job")
    ap.add_argument("--prefer", type=int, default=None)
    ap.add_argument("--min-free-mb", type=int, default=None)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.status:
        for g, s in status().items():
            print(f"GPU {g}: {s}")
        return 0
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given")
    g = acquire_gpu(a.name, prefer=a.prefer, min_free_mb=a.min_free_mb)
    print(f"[sentinel.gpu] {a.name} -> GPU {g}", file=sys.stderr, flush=True)
    return subprocess.call(cmd, env=os.environ.copy())


if __name__ == "__main__":
    raise SystemExit(main())
