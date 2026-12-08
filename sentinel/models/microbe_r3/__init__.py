# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Microbe round 3 (M3): R3-A SeqShare-X and its controls.

Governing texts: ``docs/preregistration/microbe_round3_amendment.md`` (stamped, row ``4df0147dcb8a``),
``docs/preregistration/microbe_round3_route.md`` and ``docs/preregistration/microbe_round3_lead_rulings.md``.

This package lies outside ``sentinel/models/microbe/`` on purpose. The NEON single-look guard hashes
``sentinel/models/microbe/*.py`` into the NEON freeze, so round-3 code placed here cannot change the NEON scoring hash
(amendment §3.3). Every R3-A entry point calls :func:`sentinel.models.microbe_r3.guard.require_round3_stamp` first.
"""
