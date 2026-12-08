# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""TabPFN for the England look, pinned (England driver review fix E3).

TabPFN v2 is the strongest simple baseline of two heads: ``tabpfn_clr`` for TON and ``tabpfn_v4clr`` for log_doc.
This module pins three things, which :func:`verify` checks before any England prediction:
- **The package:** ``tabpfn`` 2.2.1. It is the last 2.x release, under the Prior Labs Licence 1.1 (Apache-2.0 plus
  attribution).
- **The checkpoint:** ``tabpfn-v2-regressor.ckpt`` in TabPFN's cache, 44,390,977 bytes. Its sha256 is pinned by
  the ``CKPT_SHA256`` constant of this module, which is itself in the England code pin and in the driver's
  ``FIT_MODULES`` (England re-check X-5). It is passed to the regressor explicitly (``model_path``), so no other weights load.
- **The compatibility shim, vendored here** rather than imported from ``chemtox``. TabPFN 2.x imports the private
  helper ``sklearn.utils.validation._is_pandas_df``, which newer scikit-learn removed. The shim re-creates that one
  helper in-process, and is a no-op where scikit-learn still has it. Telemetry is off.

**TabPFN's in-context fit is the network reading its training matrix at prediction time.** It is not a parameter
fit. It runs where the prediction runs: before the claim, in the pre-claim England prediction step (fix E4).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

VERSION = "2.2.1"
CKPT_NAME = "tabpfn-v2-regressor.ckpt"
CKPT_SIZE = 44390977
CKPT_SHA256 = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"


class TabPFNPinError(RuntimeError):
    """The installed TabPFN, its checkpoint or the shim differ from the pins."""


def _patch_sklearn_compat() -> None:
    import sklearn.utils.validation as V

    if not hasattr(V, "_is_pandas_df"):
        import sys

        def _is_pandas_df(X):
            pd = sys.modules.get("pandas")
            return pd is not None and isinstance(X, pd.DataFrame)

        V._is_pandas_df = _is_pandas_df


def checkpoint_path() -> Path:
    return Path.home() / ".cache" / "tabpfn" / CKPT_NAME


def verify() -> dict:
    import importlib.metadata as md

    v = md.version("tabpfn")
    if v != VERSION:
        raise TabPFNPinError(f"tabpfn {v} installed; the England look is pinned to {VERSION}")
    f = checkpoint_path()
    if not f.is_file() or f.stat().st_size != CKPT_SIZE:
        raise TabPFNPinError(f"TabPFN checkpoint {f} is missing or not {CKPT_SIZE} bytes")
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    if h != CKPT_SHA256:
        raise TabPFNPinError(f"TabPFN checkpoint sha256 {h[:12]}… differs from the pin {CKPT_SHA256[:12]}…")
    return {"version": v, "checkpoint": str(f), "size": CKPT_SIZE, "sha256": h,
            "shim_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def load():
    """(TabPFNRegressor, checkpoint path), after :func:`verify`, with the shim applied and telemetry off."""
    verify()
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    _patch_sklearn_compat()
    from tabpfn import TabPFNRegressor

    return TabPFNRegressor, str(checkpoint_path())
