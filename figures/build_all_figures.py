"""Build all 6 CalGEP publication figures (5 main + 1 supplementary) for Elsevier CILS & CBC."""

from __future__ import annotations

import Fig1_spectra_chemometrics
import Fig2_empirical_calibration
import Fig3_pbmc_rescue
import Fig4_crosstissue_discovery
import Fig5_crispr_validation
import FigS1_theory_and_sensitivity


def main() -> None:
    builders = [
        ("Fig 1 (Synthetic overlapping-spectra chemometric validation)", Fig1_spectra_chemometrics.main),
        ("Fig 2 (Empirical spectral calibration across 4 atlases & LODO)", Fig2_empirical_calibration.main),
        ("Fig 3 (Kang PBMC K=10 rescue, 2x2 factorial, donor drift & de-theft)", Fig3_pbmc_rescue.main),
        ("Fig 4 (Cross-tissue 3-UMAP discovery & unified-scale marker DotPlot)", Fig4_crosstissue_discovery.main),
        ("Fig 5 (Papalexi CRISPR UMAPs, 26-group ranking & repression DotPlot)", Fig5_crispr_validation.main),
        ("Fig S1 (Theorems 1-3 numerical verification & sparse CSR CPU scaling)", FigS1_theory_and_sensitivity.main),
    ]
    for label, fn in builders:
        print(f"[BUILD] {label}...", flush=True)
        fn()
    print("[DONE] All 6 Elsevier CILS & CBC figures built cleanly.", flush=True)


if __name__ == "__main__":
    main()
