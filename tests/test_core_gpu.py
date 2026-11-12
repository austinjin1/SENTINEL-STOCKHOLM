# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The GPU lock helper: a card is never handed out on a memory test alone, and never when the state of the machine
cannot be read (project rule of 2026-11-12; lead rulings of 03:12 and 03:35 EST).

This file tests ``sentinel.core.gpu`` — **the module the project runs** — and never a copy beside itself: a test
that loads its own neighbour would keep reporting green against a stale file. ``nvidia-smi`` is never called: the
two query functions and the pid-owner lookup are stubbed, and the lock files go to a temporary directory.
"""

from __future__ import annotations

import importlib
import os

import pytest

from sentinel.core import gpu as _gpu
from sentinel.core import paths


@pytest.fixture()
def gpu(tmp_path):
    """``sentinel.core.gpu`` re-imported with a temporary lock directory and a cap of 0,1,5.

    The module reads ``ALLOWED``, ``_CAP`` and ``_LOCK_DIR`` at import, so the cap and the environment are set
    first and the module is reloaded; the real values are restored and the module reloaded again afterwards, so no
    later test sees a patched helper."""
    old_env, old_root, old_vis = (os.environ.get("SENTINEL_GPUS"), paths.RUNS_ROOT,
                                  os.environ.get("CUDA_VISIBLE_DEVICES"))
    locks = tmp_path / ".gpu_locks"
    locks.mkdir()
    (locks / "ALLOWED").write_text("0,1,5")
    os.environ["SENTINEL_GPUS"] = "0,1,5"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    paths.RUNS_ROOT = tmp_path
    mod = importlib.reload(_gpu)
    assert mod.ALLOWED == [0, 1, 5] and mod._LOCK_DIR == locks
    try:
        yield mod
    finally:
        for k, v in (("SENTINEL_GPUS", old_env), ("CUDA_VISIBLE_DEVICES", old_vis)):
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        paths.RUNS_ROOT = old_root
        importlib.reload(_gpu)


@pytest.fixture()
def ok(gpu, monkeypatch):
    """The helper with a healthy machine: three cards with memory, no compute process anywhere. Each test that
    cares replaces one of the two queries; nothing is assigned to the module itself, so the real functions are
    always recoverable."""
    monkeypatch.setattr(gpu, "free_mb", lambda: {0: 11000, 1: 11000, 5: 11000})
    monkeypatch.setattr(gpu, "compute_pids", lambda: {})
    return gpu


def test_the_test_file_uses_the_installed_module(gpu):
    """Guard against the mistake this file was rewritten to remove: never test a copy next to the test."""
    assert gpu is _gpu
    assert gpu.__file__.endswith("sentinel/core/gpu.py")
    assert "scratchpad" not in gpu.__file__ and os.path.dirname(gpu.__file__) != os.path.dirname(__file__)


# ------------------------------------------------------------------ another user's process on a card
def test_a_card_with_another_users_process_is_skipped_and_its_lock_released(ok, monkeypatch):
    monkeypatch.setattr(ok, "compute_pids", lambda: {0: [999001], 1: []})
    monkeypatch.setattr(ok, "_pid_is_foreign", lambda pid: pid == 999001)
    assert ok.acquire_gpu("job", wait=False) == 1
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    fh = ok._try_lock(0, "probe")                                 # the rejected card must be free again
    assert fh is not None
    fh.close()


def test_a_memory_test_alone_never_hands_out_a_card(ok, monkeypatch):
    """The GPU 9 case of 2026-11-12 03:25 EST: lock free, 6,094 MiB free, another user's 4,917 MiB on it."""
    monkeypatch.setattr(ok, "free_mb", lambda: {0: 6094, 1: 300, 5: 300})
    monkeypatch.setattr(ok, "compute_pids", lambda: {0: [3072379]})
    monkeypatch.setattr(ok, "_pid_is_foreign", lambda pid: pid == 3072379)
    with pytest.raises(RuntimeError, match="no free GPU"):
        ok.acquire_gpu("job", wait=False, min_free_mb=6000)


def test_our_own_processes_are_never_foreign(ok, monkeypatch):
    monkeypatch.setattr(ok, "compute_pids", lambda: {0: [os.getpid()]})
    assert ok.foreign_pids(0) == []
    assert ok.acquire_gpu("job", wait=False) == 0


def test_the_real_owner_lookup_on_our_own_process(gpu):
    assert gpu._pid_uid(os.getpid()) == os.getuid()
    assert gpu._pid_is_foreign(os.getpid()) is False


def test_a_pid_that_has_gone_does_not_keep_a_card_out_of_use(ok, monkeypatch):
    monkeypatch.setattr(ok, "compute_pids", lambda: {0: [999002]})
    monkeypatch.setattr(ok, "_pid_uid", lambda pid: None)
    assert ok.foreign_pids(0) == []
    assert ok.acquire_gpu("job", wait=False) == 0


def test_the_gone_pid_path_is_the_real_one(gpu):
    pid = 4194303                                                  # above the usual pid_max
    assert not os.path.exists(f"/proc/{pid}")
    assert gpu._pid_uid(pid) is None and gpu._pid_is_foreign(pid) is False


def test_an_unreadable_process_is_treated_as_foreign(gpu, monkeypatch):
    def boom(pid):
        raise PermissionError(pid)

    monkeypatch.setattr(gpu, "_pid_uid", boom)
    assert gpu._pid_is_foreign(999003) is True


def test_every_rejection_says_which_card_and_why(ok, monkeypatch, capsys):
    monkeypatch.setattr(ok, "free_mb", lambda: {0: 11000, 1: 2000, 5: 2000})
    monkeypatch.setattr(ok, "compute_pids", lambda: {0: [999004]})
    monkeypatch.setattr(ok, "_pid_is_foreign", lambda pid: pid == 999004)
    with pytest.raises(RuntimeError, match="no free GPU"):
        ok.acquire_gpu("job", wait=False, min_free_mb=6000)
    err = capsys.readouterr().err
    assert "GPU 0 not taken" in err and "another user" in err and "999004" in err
    assert "GPU 5 not taken" in err and "2000 MiB free" in err


# ------------------------------------------------------------------ fail closed when the state is unknown
def test_both_real_queries_return_none_when_nvidia_smi_cannot_be_run(gpu, monkeypatch):
    """The real implementations (this test takes the unstubbed helper): an OSError from the subprocess becomes
    None ("unknown"), never {}."""
    monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no nvidia-smi")))
    assert gpu.free_mb() is None
    assert gpu._uuid_to_index() is None
    assert gpu.compute_pids() is None


def test_no_card_is_handed_out_when_the_memory_query_fails(ok, monkeypatch):
    monkeypatch.setattr(ok, "free_mb", lambda: None)
    with pytest.raises(ok.GpuStateUnknown, match="cannot be read"):
        ok.acquire_gpu("job", wait=False, min_free_mb=6000)
    for g in (0, 1, 5):                                            # no card left locked by the refused pass
        fh = ok._try_lock(g, "probe")
        assert fh is not None
        fh.close()


def test_no_card_is_handed_out_when_the_process_query_fails(ok, monkeypatch):
    monkeypatch.setattr(ok, "compute_pids", lambda: None)
    with pytest.raises(ok.GpuStateUnknown, match="compute processes"):
        ok.acquire_gpu("job", wait=False, min_free_mb=6000)


def test_an_unreadable_state_keeps_waiting_when_wait_is_true(ok, monkeypatch, capsys):
    monkeypatch.setattr(ok, "compute_pids", lambda: None)

    class Stop(Exception):
        pass

    monkeypatch.setattr(ok.time, "sleep", lambda _s: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        ok.acquire_gpu("job", wait=True, poll_s=0.01, min_free_mb=6000)
    assert "no card not taken" in capsys.readouterr().err
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""


def test_foreign_pids_refuses_to_guess_when_the_table_is_unknown(ok, monkeypatch):
    monkeypatch.setattr(ok, "compute_pids", lambda: None)
    with pytest.raises(ok.GpuStateUnknown):
        ok.foreign_pids(0)


def test_a_gpu_missing_from_the_memory_table_is_not_a_free_pass(ok, monkeypatch):
    """Before the fix, ``and free`` meant an empty-but-valid table skipped the memory test altogether."""
    monkeypatch.setattr(ok, "free_mb", lambda: {})
    with pytest.raises(RuntimeError, match="no free GPU"):
        ok.acquire_gpu("job", wait=False, min_free_mb=6000)


# ------------------------------------------------------------------ the permitted list
def test_a_request_outside_the_cap_is_refused_not_widened(tmp_path):
    """A job that asks only for forbidden cards refuses; it is never handed the whole cap."""
    old_env, old_root = os.environ.get("SENTINEL_GPUS"), paths.RUNS_ROOT
    locks = tmp_path / ".gpu_locks"
    locks.mkdir()
    (locks / "ALLOWED").write_text("0,1,3,4,5,6,7,8,9")
    os.environ["SENTINEL_GPUS"] = "2"
    paths.RUNS_ROOT = tmp_path
    try:
        mod = importlib.reload(_gpu)
        assert mod.ALLOWED == [] and mod.REQUESTED == [2]
        with pytest.raises(RuntimeError, match="outside the lead's cap"):
            mod.check_allowed()
        with pytest.raises(RuntimeError, match="outside the lead's cap"):
            mod.acquire_gpu("job", wait=False)
    finally:
        os.environ.pop("SENTINEL_GPUS", None) if old_env is None else os.environ.__setitem__("SENTINEL_GPUS",
                                                                                             old_env)
        paths.RUNS_ROOT = old_root
        importlib.reload(_gpu)


def test_the_live_cap_file_excludes_gpu_2():
    """GPU 2 carries another user's work for the whole campaign and is unreachable through the helper."""
    assert 2 not in _gpu._CAP, f"the lead's cap file lists GPU 2: {_gpu._CAP}"
    assert 2 not in _gpu.ALLOWED


def test_the_installed_module_is_the_patched_one():
    """The foreign-process check and the fail-closed queries are present in what the project runs."""
    for name in ("GpuStateUnknown", "check_allowed", "compute_pids", "foreign_pids", "_pid_uid", "_pid_is_foreign"):
        assert hasattr(_gpu, name), f"sentinel.core.gpu has no {name}"
    import inspect

    src = inspect.getsource(_gpu.acquire_gpu)
    assert "refuse_foreign" in src and "and free and" not in src
