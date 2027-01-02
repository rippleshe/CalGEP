# CalGEP

**CalGEP: calibrated detection and mitigation of coordinate leakage in single-cell gene program mapping with fixed dictionaries**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/badge/Version-v1.2.2-green.svg)](https://github.com/rippleshe/CalGEP/releases)

Projecting perturbed single-cell RNA-seq queries onto a frozen unperturbed gene expression program (GEP) dictionary $H \in \mathbb{R}_{\ge 0}^{K \times G}$ preserves comparable biological coordinates across experiments, yet low reconstruction error does not imply accurate reference coordinates. Whenever an unmodeled response $W^*$ shares genes with $H$, closed-set non-negative least squares (Closed-NNLS) absorbs shared expression into correlated reference usages (**coordinate leakage**) while truncating the observable residual. Opening the dictionary naively fails in reverse: single-matrix spectral denoising rules retain spurious components on unperturbed tissue carrying biological covariance and donor variation, whereas unconstrained joint expansion transfers reference markers into novel factors.

**CalGEP** is a sparse CPU Python package for matched-protocol, quality-controlled $\log(1 + \mathrm{CP10K})$ scRNA-seq matrices. Operating under one nominal significance level ($\alpha = 0.01$) with fixed canonical defaults and no pathway priors, it holds $H$ fixed across three stages:

1. **Exact Closed-Set Projection & Reference-Centered Residuals (Theorems 1 & 2):** Solves $C_0 = \arg\min_{C \ge 0} \frac{1}{2}\|X - C H\|_F^2$ via thin-QR/SVD active-set NNLS and subtracts the usage-matched reference residual mean $\mu$ (preserving detectability at 100% perturbation prevalence).
2. **Empirical Reference-Residual Spectral Calibration (Theorem 2):** Compares leading singular values of $R = X - C_0 H - \mathbf{1}\mu^\top$ against a compact low-rank `ReferenceSketch` combining truncated $k$-NN importance weighting (Ionides, 2008), rectangular BBP singular-value shrinkage with orthogonal quadrature, and split-subspace ANOVA donor-block resampling ($D \ge 6$ reference donors recommended). Whenever $\hat{L} = 0$, $C_0$ is returned directly.
3. **Anchor-Guided Overlap-Regularized HALS & Signed Readout (Theorems 3 & 4):** When $\hat{L} > 0$, holds $H$ fixed and minimizes

$$\min_{C, U, W \ge 0}\; \mathcal{J}_\beta(C, U, W) = \frac{1}{2}\|X - C H - U W\|_F^2 + \frac{\beta}{2}\sum_{m=1}^{\hat{L}} \|u_m\|_2^2 \|\bar{H} w_m\|_2^2, \qquad \bar{H} = \frac{H}{\|H\|_2},$$

at canonical $\beta = 1$ (monotone step size $1/(1+\beta) = 1/2$) to repair leaked reference coordinates $C$ without transferring reference markers, returning the mixing-invariant novelty score $a_i = \|(UW)_{i,:}\|_2$ and a post-hoc signed OLS readout $W_\pm$ on Stage-1 centered $R$.

---

## Key Empirical Highlights (Four Public Human Cohorts)

Full per-task breakdowns, ablations, and sensitivity tables are compiled automatically in [`results/SUMMARY_TABLES.md`](results/SUMMARY_TABLES.md) and the accompanying manuscripts (`manuscript/elsevier_chemolab/` and `manuscript/elsevier_cbc/`).

| Evaluation Pillar | Benchmark Scope | CalGEP (`v1.2.2`) | Primary Comparator |
| :--- | :--- | :--- | :--- |
| Synthetic overlapping spectra | $K=3, G=512, L \in \{0,1,2\}$, 5 seeds, AR(1) $\phi=0.55$ | **1%** null FP (**0/100** val.\ null); **60/60 (100%)** exact rank; blind OPA & structured init.\ span **$< 2\times 10^{-4}$** (NRMSE **0.141 / 0.239**, $\cos$ **0.99 / 0.95**) | Fixed-$H$ MCR-ALS: blind OPA NRMSE **0.49–0.70** ($\cos$ **0.88–0.92**, $H_1$ anchor theft); structured **0.115–0.656** (blind NNDSVD 0.101); Ref.\ $Q$-gate **4%** null FP; ScreeNOT **100%** |
| Empirical null silence | 400 within-split null blocks (70 splits); disjoint $Y_{\mathrm{dict}}/Y_{\mathrm{cal}}$; 19 shifts; 12 LODO donors | **0/400** nulls; **0/10** disjoint nulls; **0/19** shifts; **0/12** LODO; **0/24** doublets | Ref.\ $Q$-gate: **9/55** nulls (**9/20** Zheng), **3/12** LODO, **0/20** Papalexi KO; ScreeNOT: **85.5%** nulls, **12/12** LODO |
| Coordinate leakage mitigation (semi-synthetic) | 27 paired spike-in conditions; 5-seed $2\times 2$ shift-vs-leakage factorial | **53.2%** spike-in error cut; **-40.0%** active-cell $L_2$ error & **61.6%** shift retained when shift + leakage coexist | Gated Fixed-$H$ MCR-ALS: **-31.3%** coexisting, **45.7%** shift retained; Joint-MU: **-27.9%**; $\beta=0$: **31.7%** retained |
| Real IFN-$\beta$ blood rescue (Kang PBMC) | 8 paired SLE donors; 8-fold LODO shrinkage control; 6-task matched-gate benchmark | Paired drift **-30.4% to -30.7%** ($P = 0.0078$); LODO drift **-32.8%** (F1 **0.753**); State F1 **0.703** | Gated Fixed-$H$ MCR-ALS: LODO **-23.2%** (F1 **0.722**), State F1 **0.663** (**5.7×** slower); Centroid shrinkage: **-5.2%** (F1 **0.660**) |
| Prior-free cross-tissue & CRISPR recovery | Baron unseen acinar (15%); Papalexi ECCITE-seq (26 target groups, 3 replicates) | Acinar PR-AUC **0.989** ($47\times$); *IFNGR* targets ranked **1–5/26** ($P = 1.52\times 10^{-5}$; frozen LORO **14/15**); disjoint DE $r = \mathbf{0.778}$ | No pathway priors; single-threaded CPU median **1.19 s** (**3.3×** vs Joint-MU, **5.7×** vs MCR-ALS, **12×** vs iNMF-MU); 64.6k cells in **12.0–14.2 s** |

---

## Installation

Python $\ge 3.9$ is required. The core library depends only on `numpy`, `scipy`, and `scikit-learn`:

```bash
git clone https://github.com/rippleshe/CalGEP.git
cd CalGEP
pip install -e .
```

To use the AnnData adapter, benchmark suites, and publication figure builders, install the optional dependencies:

```bash
pip install -e ".[bench]"
```

---

## Quick Start

### NumPy / SciPy CSR Matrix API

```python
from calgep import build_reference_sketch, fit_calgep

# 1. Build compact raw-count-free reference sketch offline (pass ref_donors when D >= 6 donors exist)
sketch = build_reference_sketch(X_ref, H_ref, ref_donors=None, seed=0)

# 2. Map non-negative log1p-normalized query (dense ndarray or scipy.sparse.csr_matrix)
res = fit_calgep(X_query, H_ref, ref_sketch=sketch, alpha=0.01, seed=0)
```

| Output Key | Manuscript Symbol | Shape | Description |
| :--- | :---: | :---: | :--- |
| `k_new` | $\hat{L}$ | `int` | Detected novel program rank (`0` on calibrated reference nulls) |
| `C_ref` | $C$ | `(N, K)` | Repaired reference program usages under frozen $H$ |
| `C_new` | $U$ | `(N, k_new)` | Non-negative novel program usages |
| `H_new` | $W$ | `(k_new, G)` | Unit-$\ell_2$ non-negative novel gene programs |
| `novelty_score` | $a_i = \|(UW)_{i,:}\|_2$ | `(N,)` | Per-cell novelty score invariant under admissible intra-block mixing |
| `H_signed` | $W_\pm$ | `(k_new, G)` | Post-hoc signed OLS readout on Stage-1 centered $R$ for bidirectional/LOF profiling |

### Scanpy / AnnData API

```python
from calgep import fit_calgep_anndata

# Validates log1p scale, aligns genes to ref_genes, and writes:
#   adata_query.obsm["X_calgep_ref"], adata_query.obsm["X_calgep_new"],
#   adata_query.obs["calgep_novelty"], adata_query.uns["calgep"]
res = fit_calgep_anndata(
    adata_query,
    H_ref,
    ref_genes=ref_genes,
    ref_sketch=sketch,
    donor_key="donor",
)
```

---

## Verification & Reproduction

Run the 30 mathematical invariant unit tests and the self-contained synthetic AnnData smoke test immediately after installation (no raw datasets required):

```bash
python tests/test_calgep.py --unit
python tests/quickstart_anndata.py --synthetic
python benchmarks/chemometrics_spectra_audit.py
python benchmarks/synthetic_stress_audit.py
```

Reproduce all publication figures, synchronized LaTeX macros, and manuscript PDFs:

```bash
python reproduce.py --mode figures
pwsh -File manuscript/elsevier_chemolab/compile.ps1
pwsh -File manuscript/elsevier_cbc/compile.ps1
```

All benchmark scripts in `benchmarks/` operate on the four public human scRNA-seq cohorts below (placed under `data/raw/`, excluded from version control):

| Cohort | Accession / Source | Expected Local File(s) |
| :--- | :--- | :--- |
| Kang PBMC (IFN-$\beta$, 8 SLE donors) | `GSE96583` | `data/raw/kang_pbmc.h5ad`, `data/raw/lodo/kang_meta.tsv.gz` |
| Baron Human Pancreatic Islets (4 donors) | `GSE84133` | `data/raw/pancreas.h5ad`, `data/raw/lodo/baron_human{1..4}.csv.gz` |
| 10x Genomics Zheng-68k PBMC (1 donor, 8 ch.) | 10x Genomics | `data/raw/zheng_68k_pbmc.h5ad` |
| Papalexi ECCITE-seq (26 CRISPR target groups) | `GSE153056` | `data/raw/papalexi_eccite.h5ad` |

---

## Operating Scope & Boundaries

- **Matched-protocol $\log(1 + \mathrm{CP10K})$ scope:** CalGEP targets linear program mapping on matched-protocol, quality-controlled $\log(1 + \mathrm{CP10K})$ matrices; workflows centered on cross-protocol batch integration or raw-UMI droplet count modeling remain better served by dedicated integration tools. High-ambient droplet datasets benefit from upstream decontamination (e.g., CellBender or SoupX) prior to mapping.
- **Finite-reference nonparametric calibration:** Spectral calibration provides conservative finite-reference filtering ($\mathrm{FPR} < \alpha$ empirically across $\alpha \in [0.005, 0.50]$); donor-block resampling trades moderate-shift sensitivity when few reference donors are available ($D \ge 6$ recommended).
- **Approximate anchors & two-stage centering:** Biological NMF dictionaries satisfy Theorem 3's zero-overlap anchor conditions approximately. Because Stage 3 fits uncentered non-negative $X$ to keep $C$ anchored when $H\mu < 0$, persistent shared backgrounds can partially enter non-negative $W$ once $\hat{L} > 0$, while coordinate mitigation $C$ and Stage-1 centered readout $W_\pm$ remain stable across tested near-orthogonal and near-$H$ backgrounds.

---

## Repository Structure

```text
CalGEP/
├── calgep/                    # Pure CPU core library (numpy, scipy, scikit-learn)
│   ├── nnls.py                # Exact zero-jitter thin-QR/SVD active-set NNLS & sparse operators
│   ├── sketch.py              # Raw-count-free ReferenceSketch, truncated k-NN weights & BBP shrinkage
│   ├── gate.py                # Empirical Multinomial-Gram & ANOVA donor-block spectral gate
│   ├── solver.py              # Anchor-constrained cone HALS, ||(UW)_i||_2 score & signed readout
│   ├── core.py                # Top-level fit_calgep API and input contract validation
│   ├── anndata_io.py          # Scanpy / AnnData adapter with gene-alignment and scale guards
│   └── synthetic.py           # Negative-binomial synthetic open-set scRNA-seq generator
├── benchmarks/                # Four-cohort benchmark suites and shared reporting utilities
├── figures/                   # Matplotlib scripts & caches for Figs. 1–4 and Figs. S1–S2
├── results/                   # Structured CSV outputs, SUMMARY_TABLES.md & consistency manifest
├── tests/                     # 30 unit tests, hygiene checks, and AnnData quickstart demo
├── manuscript/                # Elsevier submission sources & PDFs (CHEMOLAB & CBC)
├── reproduce.py               # Unified reproduction CLI
├── pyproject.toml             # Package configuration
├── CITATION.cff               # Machine-readable citation metadata
└── LICENSE                    # MIT License
```

---

## Citation & License

If you use CalGEP in your research, please cite this repository (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{she2026calgep,
  author  = {She, Shuo},
  title   = {CalGEP: calibrated detection and mitigation of coordinate leakage in single-cell gene program mapping with fixed dictionaries},
  year    = {2026},
  version = {1.2.2},
  url     = {https://github.com/rippleshe/CalGEP}
}
```

- **Author:** Shuo She (MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, Changsha 410081, China; ORCID: [0009-0003-9446-9618](https://orcid.org/0009-0003-9446-9618))
- **Contact:** `shuoshe@hunnu.edu.cn`
- **License:** MIT License ([`LICENSE`](LICENSE))
