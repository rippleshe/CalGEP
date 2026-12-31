"""Build all 5 CalGEP publication figures (4 main + 1 supplementary) in Elsevier CBC format."""

from __future__ import annotations

import Fig1_null_umaps
import Fig2_pbmc_rescue
import Fig3_crosstissue_discovery
import Fig4_crispr_validation
import FigS1_pbmc_lineages_umap


def main() -> None:
    builders = [
        ("Fig 1 (Dual-cohort healthy null UMAPs, matched L=1)", Fig1_null_umaps.main),
        ("Fig 2 (Kang PBMC UMAPs, rescue, donor drift & de-theft)", Fig2_pbmc_rescue.main),
        ("Fig 3 (Cross-tissue 2x3 UMAPs & marker DotPlot)", Fig3_crosstissue_discovery.main),
        ("Fig 4 (Papalexi CRISPR UMAPs, ranking & repression DotPlot)", Fig4_crispr_validation.main),
        ("Fig S1 (Kang PBMC 4-method 7-lineage UMAPs)", FigS1_pbmc_lineages_umap.main),
    ]
    for label, fn in builders:
        print(f"[BUILD] {label}...", flush=True)
        fn()
    print("[DONE] All 5 Elsevier CBC figures built cleanly.", flush=True)


if __name__ == "__main__":
    main()
