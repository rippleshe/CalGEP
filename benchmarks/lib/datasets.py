"""Dataset loaders, reference atlas construction, structured result paths, and system utilities."""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF

from calgep import fit_nnls_batch

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
MANUSCRIPT_EN_DIR = REPO_ROOT / "manuscript" / "en"
MANUSCRIPT_ZH_DIR = REPO_ROOT / "manuscript" / "zh"
LATEX_DIR = REPO_ROOT / "manuscript" / "elsevier_cbc"

RESULT_CATEGORIES: dict[str, str] = {
    # Calibration & sensitivity
    "null_calibration_rmt.csv": "calibration",
    "null_covariate_stress.csv": "calibration",
    "donor_lodo_null_and_rare.csv": "calibration",
    "calibration_fpr_alpha_curve.csv": "calibration",
    "sketch_vs_fullgene_audit.csv": "calibration",
    "calibration_nq_scaling.csv": "calibration",
    "donor_count_power.csv": "calibration",
    "multiprog_rank_confusion.csv": "calibration",
    "alpha_and_sketch_sensitivity.csv": "calibration",
    "draw_convergence.csv": "calibration",
    "init_stability.csv": "calibration",
    "knn_sensitivity.csv": "calibration",
    "kref_robustness.csv": "calibration",
    "ortho_beta_sensitivity.csv": "calibration",
    "ortho_beta_multicohort_sensitivity.csv": "calibration",
    "dictionary_robustness.csv": "calibration",
    "papalexi_loro_null.csv": "calibration",
    "matching_leakage_stress.csv": "calibration",
    "lodo_gate_and_mean_audit.csv": "calibration",
    "covariate_mean_discrepancy.csv": "calibration",
    "qc_doublet_ambient_stress.csv": "calibration",
    "ref_q_gate_comparison.csv": "calibration",
    "fullgene_q_vs_sigma1_audit.csv": "calibration",
    "fullgene_q_vs_sigma1_nb1000.csv": "calibration",
    "synthetic_stress_saturation.csv": "calibration",
    "synthetic_stress_sparsity.csv": "calibration",
    "synthetic_stress_collinear_batch.csv": "calibration",
    "disjoint_dict_cal_audit.csv": "calibration",
    "neff_covariate_audit.csv": "calibration",
    # Benchmarks & ablations
    "benchmark_track1_gep.csv": "benchmarks",
    "benchmark_track2_plugin_gate.csv": "benchmarks",
    "benchmark_track3_neural_embed.csv": "benchmarks",
    "benchmark_track3_symphony_gate.csv": "benchmarks",
    "benchmark_official_packages.csv": "benchmarks",
    "baron_raw_umi_scvi_benchmark.csv": "benchmarks",
    "ablations_five_mechanisms.csv": "benchmarks",
    "paired_hals_ablation_stats.csv": "benchmarks",
    "cpu_sparse_scaling.csv": "benchmarks",
    "track1_runtime_summary.csv": "benchmarks",
    "harmony_distortion_contrast.csv": "benchmarks",
    "supplementary_haber_blind.csv": "benchmarks",
    # Theory & coordinate repair
    "theory_prop1_leakage_paradox.csv": "theory",
    "theory_prop2a_centering_rank1.csv": "theory",
    "theory_prop2b_3_anchor_phase.csv": "theory",
    "theory_real_anchor_energy.csv": "theory",
    "overlap_boundary_sweep.csv": "theory",
    "prevalence_bbp_frontier.csv": "theory",
    "real_leakage_healing.csv": "theory",
    "real_leakage_summary.csv": "theory",
    "real_leakage_donor_stats.csv": "theory",
    "spikein_ground_truth_recovery.csv": "theory",
    "kang_stim_confusion_5seed.csv": "theory",
    "lodo_repair_vs_shrinkage.csv": "theory",
    "spikein_repair_vs_shrinkage.csv": "theory",
    "factorial_2x2_leakage_vs_stateshift.csv": "theory",
    "stage3_background_coexistence.csv": "theory",
    "m1_invariance_and_init_stability.csv": "theory",
    "chemometrics_spectra_gate.csv": "theory",
    "chemometrics_spectra_gate_val.csv": "theory",
    "chemometrics_spectra_recovery.csv": "theory",
    "chemometrics_spectra_beta.csv": "theory",
    "chemometrics_spectra_rank.csv": "theory",
    "chemometrics_spectra_profiles.csv": "theory",
    "chemometrics_spectra_band.csv": "theory",
    "chemometrics_spectra_init_summary.csv": "theory",
    "chemometrics_spectra_blind_opa.csv": "theory",
    "chemometrics_spectra_resolved.csv": "theory",
    "monocyte_precision_recall_audit.csv": "theory",
    # Biology & clinical validation
    "biology_enrichment.csv": "biology",
    "biology_enrichment_hallmark.csv": "biology",
    "biology_enrichment_hallmark_rank.csv": "biology",
    "biology_enrichment_topn_sensitivity.csv": "biology",
    "biology_lineage_stats.csv": "biology",
    "biology_signed_r_diagnosis.csv": "biology",
    "biology_signed_repression_probe.csv": "biology",
    "biology_top_genes.csv": "biology",
    "papalexi_25guide_ranking.csv": "biology",
    "papalexi_loro_26target_ranking.csv": "biology",
    "papalexi_independent_de_genes.csv": "biology",
    "papalexi_independent_de_validation.csv": "biology",
    "wpm_subspace_audit.csv": "biology",
    "lee2020_clinical_severity_patients.csv": "biology",
    "lee2020_clinical_severity_stats.csv": "biology",
    "lee2020_lopo_and_rbc_audit.csv": "biology",
    "lee2020_composition_sensitivity.csv": "biology",
    # UMAP caches
    "biology_umap_coords.csv": "umap",
    "umap_multicohort_baron_acinar.csv": "umap",
    "umap_multicohort_papalexi_ko.csv": "umap",
    "umap_multimethod_kang.csv": "umap",
    "umap_multimethod_metrics.csv": "umap",
}


def res_path(filename: str, base_dir: Path | None = None, *, mkdir: bool = False) -> Path:
    """Resolve a result file into its structured category subfolder under results/."""
    root = Path(base_dir) if base_dir is not None else RESULTS_DIR
    cat = RESULT_CATEGORIES.get(filename)
    target = (root / cat / filename) if cat is not None else (root / filename)
    if mkdir:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


CANONICAL_ISGS = {
    "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3",
    "MX1", "OAS1", "ISG20", "CXCL10", "IFITM3",
}

CANONICAL_SALM = {
    "REG3G", "REG3B", "RETNLB", "LCN2", "MMP7",
    "LYZ1", "WARS", "STAT1", "DUOX2", "SAA1",
}

CANONICAL_COVID_MONO = {
    "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "ISG20",
    "S100A8", "S100A9", "S100A12", "VCAN", "FCN1", "LYZ", "IL1B", "CCL2",
}

CANONICAL_MHCII = {
    "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "CD74", "CIITA",
}

RBC_HEMOGLOBIN_GENES = {
    "HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ",
    "ALAS2", "SLC25A37", "SLC25A39",
}

GENE_SETS_HUMAN = {
    "Type-I IFN / Antiviral ISG": {
        "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "IFITM1", "IFITM3", "MX1", "MX2",
        "OAS1", "OAS2", "OAS3", "OASL", "RSAD2", "IRF7", "STAT1", "ISG20", "EPSTI1",
        "LY6E", "HERC5", "USP18", "IFI44", "IFI44L", "IFI35", "XAF1", "BST2", "EIF2AK2",
        "DDX58", "IFIH1", "TRIM22", "PLSCR1", "PARP9", "SAMD9", "SAMD9L", "RTP4",
    },
    "Myeloid Chemokine & Inflammation": {
        "CXCL10", "CXCL11", "CXCL8", "CCL8", "CCL2", "CCL7", "CXCL9", "IL1RN", "TNFSF10",
        "TNFSF13B", "APOBEC3A", "IDO1", "GBP1", "GBP2", "GBP4", "GBP5", "SOCS1",
        "WARS", "TYMP", "FCGR1A", "FCGR1B", "SOD2", "CCL3", "CCL4", "IL1B", "TNF",
        "NFKBIA", "TNFAIP3", "G0S2", "IER3", "IER2",
    },
    "Erythroid / Platelet COVID-19 Signature": {
        "HBA1", "HBA2", "HBB", "HBD", "ALAS2", "SLC25A37", "SLC4A1", "CA1",
        "PPBP", "PF4", "MYL9", "CLU", "NRGN", "RGS18", "TSC22D1", "RIPOR2",
    },
    "MHC-II & Antigen Presentation": {
        "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1",
        "HLA-DMA", "HLA-DMB", "CD74", "CIITA", "HLA-DRB5", "HLA-DQA2",
    },
    "Myeloid Homeostatic / S100A / Lysozyme": {
        "LYZ", "S100A8", "S100A9", "S100A12", "S100A4", "S100A6", "FCN1", "VCAN",
        "CD14", "CST3", "LGALS1", "LGALS3", "FTL", "FTH1", "TYROBP", "FCER1G",
        "AIF1", "LST1", "MS4A6A", "PSAP", "GRN", "CTSS", "CTSB", "CTSD",
    },
    "Ribosomal / Translation": {
        "RPL3", "RPL4", "RPL5", "RPL6", "RPL7", "RPL8", "RPL9", "RPL10", "RPL11",
        "RPL12", "RPL13", "RPL13A", "RPL14", "RPL15", "RPL18", "RPL19", "RPL21",
        "RPL23", "RPL24", "RPL26", "RPL27", "RPL28", "RPL29", "RPL30", "RPL31",
        "RPL32", "RPL34", "RPL35", "RPL36", "RPL37", "RPL38", "RPL39", "RPLP0",
        "RPLP1", "RPLP2", "RPS2", "RPS3", "RPS3A", "RPS4X", "RPS5", "RPS6",
        "RPS7", "RPS8", "RPS9", "RPS10", "RPS11", "RPS12", "RPS13", "RPS14",
        "RPS15", "RPS16", "RPS17", "RPS18", "RPS19", "RPS20", "RPS23", "RPS24",
        "RPS25", "RPS27", "RPS27A", "RPS28", "RPS29",
    },
}

GENE_SETS_MOUSE = {
    "Mucosal Defense / Goblet / Helminth": {
        "RETNLB", "CLCA1", "FCGBP", "ZG16", "TFF3", "MUC2", "AGR2", "SPDEF",
        "REG3G", "REG3B", "ANG4", "DEF5", "DEFA5", "DEFA24", "DEFA20", "DEFA21",
        "DEFA22", "LYZ1", "MMP7", "WARS", "SAA1", "SAA2", "LCN2", "DUOX2", "DUOXA2",
        "PLA2G4C", "IL25", "DCLK1", "TRPM5", "GFI1B", "SH2D6", "RGS13", "ALOX5AP",
        "SPINK4", "ITLN1", "CLCA3B", "KRT18", "TUBA1A", "SPRR2A3", "SPRR2A2",
    },
    "Absorptive Enterocyte Metabolism": {
        "APOA1", "APOA4", "APOB", "APOC3", "FABP1", "FABP2", "RBP2", "ALDOB",
        "SI", "ANPEP", "ENPEP", "DPP4", "SLC2A2", "SLC5A1", "SLC15A1", "CYP3A11",
        "CYP2B10", "GSTA1", "GSTA4", "GSTM3", "MGAM", "TREH", "LCT", "ACE2",
        "MEP1A", "MEP1B", "PRAP1", "PCK1", "HMGCS2", "CES2A", "CES2E", "ADA",
        "AKR1B8", "CREB3L3", "MTTP", "NPC1L1", "CD36",
    },
    "Antigen Presentation / MHC-II": {
        "CD74", "H2-AA", "H2-AB1", "H2-EB1", "H2-DMA", "H2-DMB1", "H2-DMB2",
        "H2-D1", "H2-K1", "B2M", "PSMB8", "PSMB9", "TAP1",
    },
    "Ribosomal / Translation": GENE_SETS_HUMAN["Ribosomal / Translation"],
}


def load_msigdb_hallmark_gmt(path: Path | None = None) -> dict[str, set[str]]:
    """Load the 50 standard MSigDB Hallmark gene sets from local GMT (post-hoc validation only)."""
    gmt_path = Path(path) if path is not None else (REPO_ROOT / "data" / "msigdb_hallmark_2020.gmt")
    if not gmt_path.exists():
        raise FileNotFoundError(f"MSigDB Hallmark GMT not found at {gmt_path}")
    gene_sets: dict[str, set[str]] = {}
    with gmt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                name = parts[0].strip()
                genes = {g.strip().upper() for g in parts[2:] if g.strip()}
                if name and genes:
                    gene_sets[name] = genes
    return gene_sets


def has_optional_package(name: str) -> bool:
    """Return True if an optional benchmark dependency is importable."""
    return importlib.util.find_spec(name) is not None


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_rss_mb() -> float:
    """Return process peak resident memory in MiB on Linux, Windows, or macOS."""
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
        except OSError:
            pass

    if os.name == "nt":
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        if fn(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        raise RuntimeError(f"Windows K32GetProcessMemoryInfo failed (winerror={ctypes.get_last_error()}).")

    import resource

    rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss_raw / (1024.0 * 1024.0)
    return rss_raw / 1024.0


def ref_gene_mask(
    X_ref: Any,
    min_frac: float = 0.01,
    min_cells: int | None = None,
) -> np.ndarray:
    """Compute gene prevalence mask strictly on reference training cells (zero query leakage)."""
    n_cells = int(X_ref.shape[0])
    if sparse.issparse(X_ref):
        X_csc = X_ref.tocsc()
        nnz_per_gene = np.diff(X_csc.indptr)
        if min_cells is not None:
            return nnz_per_gene >= int(min_cells)
        return (nnz_per_gene / max(n_cells, 1)) >= float(min_frac)
    X_arr = np.asarray(X_ref)
    pos_per_gene = (X_arr > 0).sum(axis=0)
    if min_cells is not None:
        return pos_per_gene >= int(min_cells)
    return (pos_per_gene / max(n_cells, 1)) >= float(min_frac)


def slice_genes(X: Any, mask: np.ndarray, *, to_dense_f64: bool = False) -> Any:
    """Slice columns by boolean mask cleanly for dense or scipy.sparse matrices."""
    if sparse.issparse(X):
        sub = X.tocsc()[:, mask].tocsr()
        return sub.toarray().astype(np.float64) if to_dense_f64 else sub
    sub = X[:, mask]
    return np.asarray(sub, dtype=np.float64) if to_dense_f64 else sub


def load_h5ad_filtered(
    path: str | Path,
    min_frac: float | None = 0.01,
    min_cells: int | None = None,
    sparse_csr: bool = False,
    return_linear: bool = True,
    use_raw_if_present: bool = False,
    dtype: Any = np.float32,
) -> tuple[Any, ...]:
    """Load an h5ad log1p matrix with gene prevalence filtering and optional raw-matrix extraction."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    import anndata as ad

    adata = ad.read_h5ad(resolved)
    obs = adata.obs.copy()

    if use_raw_if_present and adata.raw is not None:
        raw_idx = [adata.raw.var_names.get_loc(g) for g in adata.var_names]
        X = adata.raw.X[:, raw_idx]
        var_names = np.asarray(adata.var_names, dtype=str)
    else:
        X = adata.X
        var_names = np.asarray(adata.var_names, dtype=str)

    n_cells = X.shape[0]
    if sparse.issparse(X):
        X_csc = X.tocsc()
        nnz_per_gene = np.diff(X_csc.indptr)
        keep = (nnz_per_gene >= min_cells) if min_cells is not None else ((nnz_per_gene / n_cells) >= (min_frac or 0.0))
        X_kept = X_csc[:, keep]
        X_out = X_kept.tocsr().astype(dtype) if sparse_csr else X_kept.toarray().astype(dtype)
    else:
        X_arr = np.asarray(X, dtype=dtype)
        pos_per_gene = (X_arr > 0).sum(axis=0)
        keep = (pos_per_gene >= min_cells) if min_cells is not None else ((pos_per_gene / n_cells) >= (min_frac or 0.0))
        X_kept = X_arr[:, keep]
        X_out = sparse.csr_matrix(X_kept) if sparse_csr else X_kept

    genes = var_names[keep]
    del adata, X
    gc.collect()

    if not return_linear:
        return X_out, genes, obs

    if sparse.issparse(X_out):
        X_lin = X_out.copy()
        X_lin.data = np.expm1(X_lin.data).astype(dtype)
    else:
        X_lin = np.expm1(X_out).astype(dtype)
    return X_out, X_lin, genes, obs


def load_kang_with_donors(
    min_frac: float = 0.01,
    sparse_csr: bool = False,
    dtype: Any = np.float32,
) -> tuple[Any, np.ndarray, pd.DataFrame]:
    """Load Kang PBMC log1p matrix aligned with per-cell donor IDs from kang_meta.tsv.gz."""
    X_out, genes, obs = load_h5ad_filtered(
        DATA_RAW_DIR / "kang_pbmc.h5ad",
        min_frac=min_frac,
        sparse_csr=sparse_csr,
        return_linear=False,
        dtype=dtype,
    )
    meta = pd.read_csv(DATA_RAW_DIR / "lodo/kang_meta.tsv.gz", sep="\t", index_col=0)
    barcodes = obs.index.str.replace("-stimulated$", "", regex=True).str.replace("-control$", "", regex=True)
    obs_out = obs.copy()
    obs_out["donor"] = meta.loc[barcodes, "ind"].astype(str).values
    return X_out, genes, obs_out


def load_baron_donors_raw_umi(
    min_frac: float | None = 0.01,
    sparse_csr: bool = True,
) -> tuple[Any, Any, np.ndarray, pd.DataFrame]:
    """Load Baron human1..4 true raw integer UMI counts AND matching log1p(CP10K) matrix."""
    umi_mats, log_mats, donor_labels, cell_types, genes_b = [], [], [], [], None
    for i in range(1, 5):
        df_b = pd.read_csv(DATA_RAW_DIR / f"lodo/baron_human{i}.csv.gz")
        g_cols = df_b.columns[3:]
        if genes_b is None:
            genes_b = np.asarray(g_cols, dtype=str)
        X_cnt = df_b[g_cols].values.astype(np.float32)
        X_log = np.log1p(X_cnt / (X_cnt.sum(axis=1, keepdims=True) + 1e-12) * 1e4).astype(np.float32)
        umi_mats.append(sparse.csr_matrix(X_cnt) if sparse_csr else X_cnt)
        log_mats.append(sparse.csr_matrix(X_log) if sparse_csr else X_log)
        donor_labels.extend([f"human{i}"] * len(df_b))
        cell_types.extend(df_b.iloc[:, 2].astype(str).tolist())
    X_umi = sparse.vstack(umi_mats, format="csr") if sparse_csr else np.vstack(umi_mats)
    X_log = sparse.vstack(log_mats, format="csr") if sparse_csr else np.vstack(log_mats)
    if min_frac is not None and min_frac > 0.0:
        keep_b = ref_gene_mask(X_umi, min_frac=min_frac)
        X_umi = slice_genes(X_umi, keep_b)
        X_log = slice_genes(X_log, keep_b)
        genes_b = genes_b[keep_b]
    obs = pd.DataFrame({"donor": np.asarray(donor_labels, dtype=str), "cell_type": np.asarray(cell_types, dtype=str)})
    return X_umi, X_log, genes_b, obs


def load_baron_donors(
    min_frac: float | None = 0.01,
    sparse_csr: bool = False,
) -> tuple[Any, np.ndarray, pd.DataFrame]:
    """Load Baron human1..4 pancreas log1p(1e4) counts, genes, and donor/cell-type metadata."""
    mats, donor_labels, cell_types, genes_b = [], [], [], None
    for i in range(1, 5):
        df_b = pd.read_csv(DATA_RAW_DIR / f"lodo/baron_human{i}.csv.gz")
        g_cols = df_b.columns[3:]
        if genes_b is None:
            genes_b = np.asarray(g_cols, dtype=str)
        X_cnt = df_b[g_cols].values.astype(np.float32)
        X_log = np.log1p(X_cnt / (X_cnt.sum(axis=1, keepdims=True) + 1e-12) * 1e4).astype(np.float32)
        mats.append(sparse.csr_matrix(X_log) if sparse_csr else X_log)
        donor_labels.extend([f"human{i}"] * len(df_b))
        cell_types.extend(df_b.iloc[:, 2].astype(str).tolist())
    X_all = sparse.vstack(mats, format="csr") if sparse_csr else np.vstack(mats)
    if min_frac is not None and min_frac > 0.0:
        keep_b = ref_gene_mask(X_all, min_frac=min_frac)
        X_all = slice_genes(X_all, keep_b)
        genes_b = genes_b[keep_b]
    obs = pd.DataFrame({"donor": np.asarray(donor_labels, dtype=str), "cell_type": np.asarray(cell_types, dtype=str)})
    return X_all, genes_b, obs


def load_lee2020_with_donors(
    min_frac: float = 0.01,
    sparse_csr: bool = True,
    dtype: Any = np.float32,
) -> tuple[Any, np.ndarray, pd.DataFrame]:
    """Load Lee et al. (2020) GSE149689 20-donor PBMC log1p matrix (Healthy, Influenza, COVID-19)."""
    path = DATA_RAW_DIR / "lee2020_covid_pbmc.h5ad"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; ensure raw h5ad data is available under data/raw/.")
    return load_h5ad_filtered(
        path,
        min_frac=min_frac,
        sparse_csr=sparse_csr,
        return_linear=False,
        dtype=dtype,
    )


def build_reference_atlas(
    X_ref: Any,
    k_ref: int,
    seed: int = 42,
    max_iter: int = 200,
    recompute_nnls: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a healthy reference NMF atlas with unit-L2 normalized program rows and residual matrix."""
    Xr = X_ref.toarray().astype(np.float64) if sparse.issparse(X_ref) else np.asarray(X_ref, dtype=np.float64)
    nmf = NMF(n_components=k_ref, init="nndsvda", max_iter=max_iter, random_state=seed)
    C_ref = nmf.fit_transform(sparse.csr_matrix(Xr))
    H_ref = nmf.components_.astype(np.float64)
    norms = np.linalg.norm(H_ref, axis=1, keepdims=True) + 1e-12
    H_ref = H_ref / norms
    if recompute_nnls:
        C_ref = fit_nnls_batch(Xr, H_ref)
    else:
        C_ref = C_ref * norms.T
    R_ref = Xr - C_ref @ H_ref
    return C_ref, H_ref, R_ref
