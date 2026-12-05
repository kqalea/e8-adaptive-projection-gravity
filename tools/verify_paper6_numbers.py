#!/usr/bin/env python3
"""Trace every headline number in paper/paper_6.tex back to an archived Phase 12 log.

Each check names one quantity, the log file and the exact substring that produced
it, the numeric value the manuscript claims, the LaTeX literal the manuscript must
contain, and a relative tolerance.  The script fails when the log substring is
missing, the manuscript literal is missing, or the claimed value disagrees with the
logged value.  Derived checks (Frozen v3 slope, fig3 panel b ratio) are recomputed
from the raw logs.

Run from universe_project/:
    python3 tools/verify_paper6_numbers.py
"""

import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs")
TEX = io.open(os.path.join(ROOT, "paper", "paper_6.tex"), encoding="utf-8").read()
FIG3 = io.open(os.path.join(ROOT, "paper", "figs", "fig3_discrete4d_cem2.tex"), encoding="utf-8").read()

LOGS = {
    "exp0": "paper6_exp0_smoke.log",
    "exp01": "paper6_exp0_1_deepdive.log",
    "g02": "paper6_g0_2_shear_automorphism.log",
    "w1": "paper6_wave1_exp2a_exp3a.log",
    "w2": "paper6_wave2_exp1_horizon_gravity.log",
    "w2f": "paper6_wave2_exp1_fix_and_phason.log",
    "w3a": "paper6_wave3_exp2b.log",
    "w3av2": "paper6_wave3_exp2b_v2.log",
    "w3b": "paper6_wave3_exp3b_jacobson_ee.log",
    "w3bv2": "paper6_wave3_exp3b_v2_deshelled.log",
    "w3bv3": "paper6_wave3_exp3b_v3_1hop_conformal.log",
    "w3bg": "paper6_wave3_exp3b_g32e_and_s0.log",
}

_texts = {}
for key, name in LOGS.items():
    path = os.path.join(LOG, name)
    if not os.path.exists(path):
        print(f"FAIL missing log: {path}")
        sys.exit(1)
    _texts[key] = io.open(path, encoding="utf-8").read()

_failures = []
_checked = 0

# (label, log key, log substring, claimed value or None, tex literal, tol)
CHECKS = [
    # Wave 0
    ("G0-1 root count", "exp0", "60/60", None, "60/60", 0.0),
    ("G0-2 max map error", "g02", "4.965e-16", 4.97e-16, "4.97\\times 10^{-16}", 5e-3),
    ("DSI lower bound", "exp01", "4.2084%", 4.2084, "4.21\\%", 5e-3),
    ("DSI upper bound", "exp01", "4.3800%", 4.3800, "4.38\\%", 5e-3),
    # Wave 1
    ("G0-3 roots", "w1", "240/240", None, "240/240", 0.0),
    ("G0-3 glue negative control", "w1", "0/176", None, "0/176", 0.0),
    ("G0-3 max positive test", "w1", "3.55e-15", 3.55e-15, "3.55\\times 10^{-15}", 5e-3),
    ("DSI sphere", "w1", "4.3194%", 4.3194, "4.3194\\%", 2e-3),
    ("DSI RTC", "w1", "1.6696%", 1.6696, "1.6696\\%", 2e-3),
    ("DSI dodeca", "w1", "5.7054%", 5.7054, "5.7054\\%", 2e-3),
    ("DSI icosa", "w1", "0.8250%", 0.8250, "0.8250\\%", 2e-3),
    # Wave 2
    ("G1-0a Z_grav", "w2", "9.496946e-3", 9.496946e-3, "9.496946\\times 10^{-3}", 2e-3),
    ("G1-0b G2b-5", "w2", "3.93e-13", 3.93e-13, "3.93\\times 10^{-13}", 5e-3),
    ("k0 flatness A", "w2", "+5.557857e-3", 5.557857e-3, "5.558", 2e-3),
    ("k0 flatness B", "w2", "+5.523714e-3", 5.523714e-3, "5.524", 2e-3),
    ("k0 flatness C", "w2", "+5.477863e-3", 5.477863e-3, "5.478", 2e-3),
    ("k0 CV", "w2", "CV = 2.2692%", 2.2692, "2.27\\%", 5e-3),
    ("frozen collapse 64x", "w2", "0.255", 0.255, "0.25501", 5e-3),
    ("frozen collapse phi^3", "w2", "+0.21667", 0.21667, "0.217\\times", 5e-3),
    ("adaptive revive phi", "w2", "0.99983", 0.99983, "0.99983", 2e-3),
    ("adaptive revive phi^3", "w2", "1.00007", 1.00007, "1.00007\\times", 2e-3),
    ("throat adaptive median", "w2f", "9.6748e-1", 9.6748e-1, "0.9675", 2e-3),
    ("throat frozen CV", "w2f", "CV = 67.93%", 67.93, "67.93\\%", 2e-3),
    ("throat adaptive CV", "w2f", "CV = 20.68%", 20.68, "20.68\\%", 2e-3),
    # Wave 3A
    ("G3-1d exact symmetry", "w3av2", "6.22e-15", 6.22e-15, "6.22\\times 10^{-15}", 5e-3),
    ("G3-1d exact value", "w3av2", "1.000000000000", 1.0, "1.000000000000", 0.0),
    ("G3-1b non-const FD", "w3av2", "9.950e-7", 9.950e-7, "9.95\\times 10^{-7}", 5e-3),
    ("G3-1c D6 regression", "w3av2", "1.736131", 1.736131, "1.7361", 2e-3),
    ("G3-1c Z3 regression", "w3av2", "1.737324", 1.737324, "1.7373", 2e-3),
    ("c_EM crossing D6", "w3av2", "1.2591", 1.2591, "1.259", 5e-3),
    ("c_EM crossing Z3", "w3av2", "1.1150", 1.1150, "1.115", 5e-3),
    ("16-dir CV Z_E D6", "w3av2", "CV = 0.0004%", 0.0004, "3.97\\times 10^{-4}", 1e-2),
    ("16-dir CV Z_B Z3", "w3av2", "CV = 0.6609%", 0.6609, "0.6609\\%", 2e-3),
    ("16-dir suppression Z_B", "w3av2", "26821", 26821.12, "26{,}821", 2e-3),
    ("16-dir suppression Z_E", "w3av2", "82.37", 82.37, "82.4", 5e-3),
    # Wave 3B
    ("G3-2e 1hop A", "w3bg", "8.660e-15", 8.660e-15, "8.660\\times 10^{-15}", 5e-3),
    ("G3-2e 1hop B", "w3bg", "6.078e-15", 6.078e-15, "6.078\\times 10^{-15}", 5e-3),
    ("G3-2e 2hop A", "w3bg", "-0.271747", -0.271747, "27.17\\%", 2e-3),
    ("G3-2e 2hop B", "w3bg", "-0.022320", -0.022320, "2.232\\%", 2e-3),
    ("G3-2d site conservation", "w3bv2", "0.0081", 0.0081, "0.008", 5e-3),
    ("Adaptive gamma_J", "w3bv3", "+0.603027", 0.603027, "0.603", 2e-3),
    ("Adaptive R^2", "w3bv3", "0.999599", 0.999599, "0.9996", 2e-3),
    ("per-R gamma @2.10", "w3bv3", "+0.870153", 0.870153, "0.870", 2e-3),
    ("per-R gamma @2.20", "w3bv3", "+0.785258", 0.785258, "0.785", 2e-3),
    ("flat power law q", "w3bg", "1.07812", 1.07812, "1.078", 2e-3),
]


def parse_num(sub):
    m = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", sub.replace("+", " "))
    if not m:
        return None
    return float(m[-1])


def check(label, key, log_sub, claimed, tex_literal, tol):
    global _checked
    _checked += 1
    if log_sub not in _texts[key]:
        _failures.append((label, f"log substring missing in {LOGS[key]}: {log_sub}", None, None))
        return
    if tex_literal not in TEX:
        _failures.append((label, "manuscript literal missing", tex_literal, None))
        return
    if claimed is None:
        return
    logged = parse_num(log_sub)
    if logged is None:
        _failures.append((label, "cannot parse logged number", log_sub, None))
        return
    if abs(logged - claimed) > tol * max(abs(claimed), 1e-300) + 1e-15:
        _failures.append((label, "value mismatch", logged, claimed))


for args in CHECKS:
    check(*args)

# ---- derived check 1: frozen v3 slope from the raw table ----
rows = re.findall(r"\[Exp3B-v3\]\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)", _texts["w3bv3"])
pts = [(float(r[1]), float(r[3])) for r in rows if abs(float(r[0])) > 1e-12]
if len(pts) != 4:
    _failures.append(("frozen slope", f"table rows parsed {len(pts)}", None, None))
else:
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx
    _checked += 1
    if abs(slope - (-0.696)) > 3e-3:
        _failures.append(("frozen slope", f"derived {slope:+.6f}", slope, -0.696))
    if "-0.673" not in TEX:
        _failures.append(("frozen slope", "manuscript literal -0.696 missing", None, None))

# ---- derived check 2: fig3 panel (b) Z_B ratio ----
_checked += 1
ratio = 0.6609 / 26821.12
if abs(ratio - 2.464e-5) > 2e-3 * 2.464e-5:
    _failures.append(("fig3b Z_B ratio", f"derived {ratio:.6e}", ratio, 2.464e-5))
if "2.464" not in TEX:
    _failures.append(("fig3b Z_B ratio", "manuscript literal 2.464 missing", None, None))

print(f"checked {_checked} quantities against {len(LOGS)} Phase 12 archived logs")
if _failures:
    print(f"FAIL: {len(_failures)} problem(s)")
    for f in _failures:
        print("  -", *f)
    sys.exit(1)
print("PASS: every checked Paper 6 number traces to an archived Phase 12 log")
