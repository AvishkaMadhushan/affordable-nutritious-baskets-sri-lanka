"""
hcommon.py - shared paths for the reproduction of the two HISTORIC developments
(2409099_Two_Historic_Developments_Report.pdf):

  H1  The diet problem and least-cost linear programming (Stigler 1945, Dantzig 1947/1990)
  H2  Optimisation under uncertainty and multiple objectives
      (Charnes & Cooper 1959, Soyster 1973, Bertsimas & Sim 2004, Mavrotas 2009, Deb et al. 2002)

The Sri Lankan basket model (33 DCS retail foods, USDA SR Legacy nutrients, 17 requirements) is
diet.py, copied unchanged from the Recent_2 folder, so all implementations use the same
basket problem. Its data come from ../external/.
"""
from __future__ import annotations

import sys
from pathlib import Path

H_DIR = Path(__file__).resolve().parents[1]                 # this implementation folder

DATA = H_DIR / "data"
OUT = H_DIR / "outputs"
FIG = OUT / "figures"
for sub in ['', 'h2_robust', 'h2_chance', 'h2_pareto', 'figures']:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

SEED = 42
