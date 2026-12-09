# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_15 (M5-F round 3): new launchers only. The two MEMLM lanes (lead ruling of 2026-12-08: w1's slot goes to a
second MEMLM lane) and the Pc-Q / free-card gated launch of the `ma_zs_flat` ablation. Static checks and shell
fragments only; nothing is fitted."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"


def test_a15_launchers_parse():
    for f in ("bioassess_r3_memlm_lanes_15.sh", "bioassess_r3_ablation_15.sh", "bioassess_r3_ma_ablation_loop_15.sh"):
        assert subprocess.run(["bash", "-n", str(EV / f)]).returncode == 0, f


def test_a15_memlm_lanes_are_disjoint_and_memlm_only():
    s = (EV / "bioassess_r3_memlm_lanes_15.sh").read_text()
    assert "--method memlm " in s and "memlmc" not in s.replace("MEMLMc is not compared", "")
    assert 'mrun M1 F-A proportion "$CONF_FA"' in s and 'mrun M2 F-A hellinger "$CONF_FA"' in s
    assert 'mrun M1 F-T "$form" "$FT1"' in s and 'mrun M2 F-T "$form" "$FT2"' in s
    assert 'mrun M1 F-Z "$form" "$CONF_FZ"' in s and "mrun M2 F-Z" not in s
    assert s.count("choose-form --method memlm --track F-A") == 1 and "--codepin-sha \"$SHA\" >> \"$LOG\"" in s
    # the takeover: after w1 is done, only the post-G4 MEMLM lane's bash is stopped, then its pass is awaited
    assert s.index('w1 done') < s.index("kill -TERM") < s.index("lane_m1 &")
    assert 'grep -q "bioassess_r3_postg4_14.sh" "/proc/$pp/cmdline"' in s
    # one CPU rule and lock with the post-G4 launcher
    p = (EV / "bioassess_r3_postg4_14.sh").read_text()
    assert 'SLOT_LOCK="$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock"' in s and "/.cpu_slot.lock" in p
    assert "(l < 60 && n < 3) || (l >= 60 && n < 2)" in s and "(l < 60 && n < 3) || (l >= 60 && n < 2)" in p


def test_a15_ft_targets_split_in_halves():
    s = (EV / "bioassess_r3_memlm_lanes_15.sh").read_text()
    frag = s[s.index('IFS=, read -r -a FT'):s.index('echo "$(date -Is) memlm_15 lanes:')]
    for conf, want in (("a,b", "[a] [b]"), ("a,b,c", "[a,b] [c]"), ("a", "[a] []"), ("", "[] []")):
        out = subprocess.run(["bash", "-c", f'CONF_FA=x; FL=/dev/null; CONF_FT="{conf}"\n{frag}\necho "[$FT1] [$FT2]"'],
                             capture_output=True, text=True).stdout.strip()
        assert out == want, (conf, out)


def test_a15_ablation_gate_before_every_pass_and_the_timing_run(tmp_path):
    a = (EV / "bioassess_r3_ma_ablation_loop_15.sh").read_text()
    assert 'SENTINEL_GPUS="${SENTINEL_GPUS:-6,7,8,9}"' in a and "hydromet_r3_loro_pcq" in a
    timing = a[a.index('if [ "$W" = "timing" ]; then'):a.index('echo "$(date -Is) $W start pid')]
    assert timing.index("gate") < timing.index("--time-only 2")
    body = a[a.index('for i in $(seq 1 "$MAX_CHUNKS")'):]
    assert body.index("gate") < body.index("pass $i start")
    for start in ("<< 'EOF'", "<< 'EOF2'"):                     # both python gates compile
        i = a.index(start) + len(start)
        end = "\nEOF\n" if start == "<< 'EOF'" else "\nEOF2\n"
        compile(a[i:a.index(end, i)], start, "exec")
    g = (EV / "bioassess_r3_ablation_15.sh").read_text()
    assert 'bioassess_r3_ma_ablation_loop_15.sh' in g and 'timing "$SHA" ma_zs_flat' in g and "5400 //" in g
    # the addendum_14 loop stays as pinned (new files only)
    assert "no_free_card" not in (EV / "bioassess_r3_ma_ablation_loop.sh").read_text()


def test_a15_gate_waits_on_no_free_card(tmp_path):
    """The free-card check: exit 0 (wait) when no card of the list is free, 1 when one is."""
    a = (EV / "bioassess_r3_ma_ablation_loop_15.sh").read_text()
    i = a.index("<< 'EOF2'") + len("<< 'EOF2'")
    snippet = a[i:a.index("\nEOF2\n", i)]
    stub = tmp_path / "sentinel" / "core"
    stub.mkdir(parents=True)
    (tmp_path / "sentinel" / "__init__.py").write_text("")
    (stub / "__init__.py").write_text("")
    (stub / "gpu.py").write_text("import os\nST = eval(os.environ['GPU_ST'])\ndef status():\n    return ST\n")
    f = tmp_path / "gate.py"
    f.write_text(snippet)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    busy = {6: "busy: x pid=1 ", 7: "busy: y pid=2 "}
    for st, rc in ((busy, 0), ({**busy, 7: "free (11011 MiB physically free)"}, 1)):
        r = subprocess.run(["python3", "-B", str(f), "6,7"], env={**env, "GPU_ST": repr(st)})
        assert r.returncode == rc, st
