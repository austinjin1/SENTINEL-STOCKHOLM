# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M3 SENTINEL-Microbe round-4 development code (R4-A).

New namespace, outside every round-3 pin and outside the NEON/England guard globs
(``sentinel/models/microbe/*.py``), so nothing here can change a frozen scoring hash.

Development rows only. Nothing in this package may open a holdout label, and no module here
imports ``sentinel.models.microbe.testlook`` or ``testlook_ea``.
"""
