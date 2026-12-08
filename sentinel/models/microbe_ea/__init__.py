# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Microbe England transfer look ``M3E/test`` (track H3; deviations 02 and 03; round-3 amendment §4).

Outside ``sentinel/models/microbe/`` on purpose: the NEON guard hashes ``sentinel/models/microbe/*.py`` into the NEON
freeze, so England code placed here cannot change the NEON scoring hash. The England driver
``scripts/eval/microbe_ea_final.py`` imports this package, so the England guard's import-closure hash covers it.
"""
