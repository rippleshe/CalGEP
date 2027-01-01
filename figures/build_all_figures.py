"""Build all 4 CalGEP publication main figures for Elsevier CILS & CBC."""

from __future__ import annotations

import Fig1_spectra_chemometrics
import Fig2_pbmc_rescue
import Fig3_crosstissue_discovery
import Fig4_crispr_validation


def main() -> None:
    builders = [
        ("Fig 1 (Overlapping-spectra unmixing & concentration parity)", Fig1_spectra_chemometrics.main),
        ("Fig 2 (Kang PBMC K=10 coordinate rescue UMAPs & W marker de-theft)", Fig2_pbmc_rescue.main),
        ("Fig 3 (Cross-tissue 3-UMAP discovery & unified-scale marker DotPlot)", Fig3_crosstissue_discovery.main),
        ("Fig 4 (Papalexi CRISPR UMAPs, 26-group cliff & repression DotPlot)", Fig4_crispr_validation.main),
    ]
    for label, fn in builders:
        print(f"[BUILD] {label}...", flush=True)
        fn()
    print("[DONE] All 4 Elsevier CILS & CBC main figures built cleanly.", flush=True)


if __name__ == "__main__":
    main()
