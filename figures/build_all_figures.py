"""Build all 6 CalGEP publication figures (5 main + 1 supplementary) for Elsevier CILS & CBC."""

from __future__ import annotations

import Fig1_spectra_chemometrics
import Fig2_null_umaps
import Fig3_pbmc_rescue
import Fig4_crosstissue_discovery
import Fig5_crispr_validation
import FigS1_pbmc_lineages_umap


def main() -> None:
    builders = [
        ("Fig 1 (Synthetic overlapping-spectra chemometric verification)", Fig1_spectra_chemometrics.main),
        ("Fig 2 (Dual-cohort healthy null UMAPs, matched L=1)", Fig2_null_umaps.main),
        ("Fig 3 (Kang PBMC UMAPs, rescue, donor drift & de-theft)", Fig3_pbmc_rescue.main),
        ("Fig 4 (Cross-tissue 2x3 UMAPs & marker DotPlot)", Fig4_crosstissue_discovery.main),
        ("Fig 5 (Papalexi CRISPR UMAPs, ranking & repression DotPlot)", Fig5_crispr_validation.main),
        ("Fig S1 (Kang PBMC 4-method 7-lineage UMAPs)", FigS1_pbmc_lineages_umap.main),
    ]
    for label, fn in builders:
        print(f"[BUILD] {label}...", flush=True)
        fn()
    print("[DONE] All 6 Elsevier CILS & CBC figures built cleanly.", flush=True)


if __name__ == "__main__":
    main()
