"""Build all CalGEP publication figures (CILS + CBC) in Elsevier format."""

from __future__ import annotations

import shutil
from pathlib import Path

import Fig1_architecture
import Fig1_spectra_chemometrics
import Fig2_null_umaps
import Fig3_pbmc_rescue
import Fig4_crosstissue_discovery
import Fig5_crispr_validation
import FigS1_pbmc_lineages_umap


def main() -> None:
    builders = [
        ("Fig 1 (CILS synthetic overlapping-spectra chemometric figure)", Fig1_spectra_chemometrics.main),
        ("Fig 1 (CBC architecture / CILS graphical abstract)", Fig1_architecture.main),
        ("Fig 2 (Dual-cohort healthy null UMAPs, matched L=1)", Fig2_null_umaps.main),
        ("Fig 3 (Kang PBMC UMAPs, rescue, donor drift & de-theft)", Fig3_pbmc_rescue.main),
        ("Fig 4 (Cross-tissue 2x3 UMAPs & marker DotPlot)", Fig4_crosstissue_discovery.main),
        ("Fig 5 (Papalexi CRISPR UMAPs, ranking & repression DotPlot)", Fig5_crispr_validation.main),
        ("Fig S1 (Kang PBMC 4-method 7-lineage UMAPs)", FigS1_pbmc_lineages_umap.main),
    ]
    for label, fn in builders:
        print(f"[BUILD] {label}...", flush=True)
        fn()
    repo_root = Path(__file__).resolve().parent.parent
    cbc_fig1 = repo_root / "manuscript" / "elsevier_cbc" / "figures" / "Fig1"
    cils_ga = repo_root / "manuscript" / "elsevier_chemolab" / "figures" / "graphical_abstract"
    cils_ga.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        src = cbc_fig1.with_suffix(ext)
        if src.exists():
            shutil.copy2(src, cils_ga.with_suffix(ext))
    print("[DONE] All Elsevier CILS & CBC figures built cleanly.", flush=True)


if __name__ == "__main__":
    main()
