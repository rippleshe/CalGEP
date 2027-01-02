"""Build all 4 main + 2 supplementary publication-grade CalGEP figures from pure-CSV caches."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

FIG_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIG_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPTS = [
    "figures.Fig1_method_tradeoffs",
    "figures.Fig2_pbmc_rescue",
    "figures.Fig3_crosstissue_discovery",
    "figures.Fig4_crispr_validation",
    "figures.FigS1_calibration_boundary",
    "figures.FigS2_breaking_points",
]


def main() -> None:
    for mod_name in SCRIPTS:
        mod = importlib.import_module(mod_name)
        mod.main()
    print("All 4 main + 2 supplementary CalGEP figures built and synced.")


if __name__ == "__main__":
    main()
