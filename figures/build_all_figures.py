"""Build all 3 CalGEP real-data publication main figures for Elsevier CILS & CBC."""

from __future__ import annotations

import Fig1_pbmc_rescue
import Fig2_crosstissue_discovery
import Fig3_crispr_validation


def main() -> None:
    builders = [
        ("Fig 1 (Kang PBMC K=10 dual-matrix lineage rescue & W marker de-theft)", Fig1_pbmc_rescue.main),
        ("Fig 2 (Cross-tissue 3-UMAP discovery & unified-scale marker DotPlot)", Fig2_crosstissue_discovery.main),
        ("Fig 3 (Papalexi CRISPR UMAPs, 26-group cliff & repression DotPlot)", Fig3_crispr_validation.main),
    ]
    for label, fn in builders:
        print(f"[BUILD] {label}...", flush=True)
        fn()
    print("[DONE] All 3 Elsevier CILS & CBC main figures built cleanly.", flush=True)


if __name__ == "__main__":
    main()
