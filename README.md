# CalGEP

**CalGEP: calibrated open-set reference mapping repairs coordinate leakage in single-cell gene expression programs**

Projecting perturbed single-cell RNA-seq (scRNA-seq) queries onto a frozen unperturbed gene expression program (GEP) dictionary $H \in \mathbb{R}_{\ge 0}^{K \times G}$ preserves comparable biological coordinates across experiments, yet low reconstruction error does not guarantee accurate reference coordinates. Whenever an unmodeled response $W^*$ shares genes with $H$, closed-set non-negative least squares (Closed-NNLS) absorbs shared expression into reference usages (**coordinate leakage**) while truncating the residual. Unconstrained joint expansion steals reference markers, and single-matrix spectral denoising rules retain spurious components on unperturbed tissue whose residuals carry biological covariance and donor variation.

CalGEP is a sparse CPU open-set reference-mapping framework designed for matched-protocol, library-normalized $\log(1 + \mathrm{CP10K})$ scRNA-seq matrices under a single nominal significance level ($\alpha = 0.01$) with fixed canonical defaults and no pathway priors. Built on three coupled theorems, it freezes $H$ and sequentially executes:

1. **Exact Closed-Set Projection and Reference-Centered Residuals (Theorems 1 & 2A):** Solves $C_0 = \arg\min_{C \ge 0} \frac{1}{2}\|X - C H\|_F^2$ via zero-jitter thin-QR/SVD active-set NNLS and centers query residuals against the usage-matched reference residual mean $\mu = R_Y^\top \pi$ (or its rank-$r$ projected mean $\hat{\mu} = \bar{\mu} + \Phi Z^\top \pi$ in compact sketch mode), preventing rank collapse at 100% perturbation prevalence.
2. **Empirical Spectral Calibration:** Compares query residual singular values against a raw-count-free low-rank `ReferenceSketch` combining offline-cached Ionides (2008) $\sqrt{N_0}$-truncated self-inclusive $k$-NN density-ratio weights ($\tilde{\rho}_i = \min\bigl(\frac{N_0}{N}\frac{d_q(i)}{d_0(i)},\,\sqrt{N_0}\bigr)$), Benaych-Georges--Nadakuditi rectangular spiked-matrix shrinkage with orthogonal quadrature ($0.76$--$0.92\times$ full-gene Multinomial bootstrap threshold; conservatism driven by finite-reference with-replacement leverage), and split-subspace ANOVA donor-block resampling with strictly within-donor orthogonal energy when multiple reference donors are provided ($D \ge 6$ recommended).
3. **Anchor-Constrained Cone HALS (Theorems 2B & 3):** When $\hat{L} > 0$, minimizes
$$
\mathcal{J}_\beta(C, U, W) = \frac{1}{2}\|X - C H - U W\|_F^2 + \frac{\beta}{2}\sum_{m=1}^{\hat{L}}\|u_m\|_2^2 \|\bar{H} w_m\|_2^2, \qquad \bar{H} = \frac{H}{\|H\|_2},
$$
at canonical $\beta = 1$ (monotone projected-gradient step size $1/(1+\beta) = 1/2$) to jointly repair leaked reference coordinates $C$ and isolate non-negative novel programs $(U, W)$, returning the intra-block mixing-invariant novelty score $a_i = \|(UW)_{i,:}\|_2$ and a post-hoc signed OLS readout $W_\pm$ for loss-of-function profiling. (In the Python API below, $(C, U, W, W_\pm, a, \hat{L})$ map directly to `C_ref`, `C_new`, `H_new`, `H_signed`, `novelty_score`, and `k_new`.)

---

## Core Four-Cohort Empirical Summary

| Evaluation Axis | Scope (Four Human Cohorts) | CalGEP Result | Key Comparison |
| --- | --- | --- | --- |
| Three-Theorem Verification | 35,000 Kang PBMC cells, 5-seed sweeps, 4-gene $K=2$ test | Theorem 1 conservation error **$3.7 \times 10^{-14}$** (100% KKT); Theorem 2A **$3/3$** at $p = 1$; Theorem 3 $K = 1$ error **$1.9 \times 10^{-7}$** | Query-mean centering drops to **$0/3$** at $p = 1$; noisy multi-reference PBMC 1D approximation **$R^2 = 0.979$** |
| Empirical Null Silence & QC Boundaries | 400 within-split non-overlapping cell-disjoint null blocks (70 splits; 200 internal + 200 single-donor external Zheng-68k), 19 shifts, 12 human LODO, 24 doublet & 18 ambient-RNA checks | Null blocks **0/400 (0/70 splits; 0/200 internal + 0/200 external)**; shifts **0/19**; 1%--10% heterotypic doublets **0/24**; 12-donor LODO **0/12 (0%)**; **0/54** detection flips (**31/32** Kang LODO exact rank agreement) | Single-matrix MSE denoising via ScreeNOT retains components on **85.5%** (342/400) of nulls, **18/19** shifts, and **12/12** LODO donors; conservative finite-reference gating trades moderate-shift power at small donor counts (0/5, 0/5, 2/5, 4/5, 5/5 for $D=3,4,6,8,12$); ambient soup triggers at 15% PBMC and 5%--10% pancreas |
| Coordinate Repair, 2×2 Factorial & 6-Task Benchmark | 27 paired spike-in conditions × 6 methods (162 fits), 5-seed $2\times 2$ leakage-vs-state-shift factorial, 5-seed Stage-2/3 background audit, 8-donor LODO shrinkage control, 6 core human tasks (within-donor cell-disjoint splits; 360 standalone + 360 plug-in) | Spike-in $C^*$ repair **53.2%** (**+6.9 pp** over NNDSVD Joint-MU-NMF, $P = 1.5 \times 10^{-8}$); $2\times 2$ pure state shift **0/5 FP, 95.9% preserved** vs **-126.3%** centroid shrinkage; coexisting shift+leakage **-40.0%** active-cell $C^*$ $L_2$ error (**61.6%** prescribed shift retained, $r = 0.823$); persistent orthogonal background audit **0/20** null FP, $C^*$ repair **50.6%–51.0%**, $W_\pm$ background $|\cos|=0.002$ ($r=0.945$); real 8/8 paired donor drift **-30.4% to -30.7%** ($P = 0.0078$); LODO drift **-32.8%** vs **-5.2%** centroid shrinkage (F1 **0.753** vs **0.660**); only standalone **0/18** null FP, Kang State F1 **0.703** | Under matched gate: ties/edges NNDSVD Joint-MU on eq.-task F1 (**0.752 vs 0.751**) while delivering **+1.3 pp** Kang State F1 (**+7.9 pp** vs Residual-SVD), **3.3×** faster CPU speed, half cross-dictionary overlap, and **+4.6 pp** over $\beta = 0$ ($P = 0.0020$, 10 random splits); $\beta = 0$ steals genuine state shift (**31.7%** retained, **17.0%** error reduction); Harmony erases **89.5%** shift at $p = 1$ |
| Prior-Free Cross-Tissue & CRISPR | Baron pancreas unseen acinar, Kang dual-axis IFN, Papalexi ECCITE-seq (26 target groups, 3 replicates; guide-associated RNA response) | Unseen acinar isolation **64×** (PR-AUC **0.991**); all five *IFNGR*-pathway target groups ranked **1--5/26** ($P = 1.52\times 10^{-5}$ under exchangeable group-rank null; frozen-dictionary LORO **14/15** top-5 hits, per-replicate fits **3/3**); disjoint 5,281-cell DE $r = \mathbf{0.778}$ (**50/50** top negative genes) | Kang $L=2$ ten-restart matched $W$ cosine mean **0.994** (min **0.977**); single-threaded CPU median **1.19 s** (**12× faster** than custom iNMF-MU **14.78 s**); 64,579 Zheng-68k cells in **12.01--14.16 s** ($N_0=20\text{k}$ synthetic $D=D_q=10$ blocks in **11.89--14.73 s**) |

---

## Installation

Python $\ge 3.9$ is required. Install the core package (`numpy`, `scipy`, `scikit-learn` only) in editable mode from the repository root:

```bash
git clone https://github.com/rippleshe/CalGEP.git
cd CalGEP
pip install -e .
```

To run the AnnData adapter, benchmark suites, and figure scripts, install the optional benchmark dependencies:

```bash
pip install -e ".[bench]"
```

---

## Quick Start

### NumPy / SciPy CSR Matrix Interface

```python
from calgep import build_reference_sketch, fit_calgep

# Offline reference residual summary (raw-count-free; pass ref_donors when D >= 6 reference donors exist)
sketch = build_reference_sketch(X_ref, H_ref, ref_donors=None, seed=0)

# X_query: non-negative log1p-normalized expression matrix (dense ndarray or SciPy CSR)
result = fit_calgep(X_query, H_ref, ref_sketch=sketch, alpha=0.01, seed=0)

k_new = result["k_new"]             # detected novel program rank L_hat (0 on calibrated reference nulls)
C_ref = result["C_ref"]             # de-leaked reference program usages C (N x K)
C_new = result["C_new"]             # novel program usages U (N x L_hat)
H_new = result["H_new"]             # non-negative novel gene programs W (L_hat x G)
novelty = result["novelty_score"]   # mixing-invariant per-cell novelty score ||(UW)_i||_2
H_signed = result["H_signed"]       # post-hoc signed OLS readout W_pm for bidirectional perturbations
```

### Scanpy / AnnData Interface

```python
from calgep import fit_calgep_anndata

# Validates non-negative log1p input, aligns genes to ref_genes, and writes
# adata_query.obsm["X_calgep_ref"], adata_query.obsm["X_calgep_new"], and adata_query.uns["calgep"]
result = fit_calgep_anndata(
    adata_query,
    H_ref,
    ref_genes=ref_genes,
    ref_sketch=sketch,
    donor_key="donor",
)
```

---

## Verification and Reproduction

Run the 29 algorithmic and mathematical invariant tests and the synthetic AnnData smoke test:

```bash
python tests/test_calgep.py --unit
python tests/quickstart_anndata.py --synthetic
```

Reproduce the manuscript figures, summary tables, and Elsevier PDFs:

```bash
python reproduce.py --mode figures
pwsh -File manuscript/elsevier_cbc/compile.ps1
```

The four public human scRNA-seq cohorts (Kang PBMC `GSE96583`, Baron Pancreas `GSE84133`, 10x Genomics Zheng-68k PBMC, and Papalexi ECCITE-seq `GSE153056`) are retrieved from their public repositories and cached locally under `data/` (excluded from version control).

---

## Repository Structure

```text
CalGEP/
├── calgep/                        # Pure CPU core algorithm library (zero benchmark dependencies)
│   ├── nnls.py                    # Zero-jitter thin-QR/SVD active-set NNLS and sparse operators
│   ├── sketch.py                  # Raw-count-free ReferenceSketch, k-NN weights, and BBP shrinkage
│   ├── gate.py                    # Empirical spectral gate and ANOVA-inspired donor-block gate
│   ├── solver.py                  # Spectral-normalized anchor-constrained cone HALS, ||UW||_2, and signed readout
│   ├── core.py                    # Top-level fit_calgep API and contract validation
│   ├── anndata_io.py              # Native Scanpy / AnnData adapter with gene-alignment guards
│   └── synthetic.py               # Controlled open-set synthetic generator
├── benchmarks/                    # Modular benchmark suites and shared evaluation library
├── figures/                       # Self-contained Matplotlib scripts for Figs. 1–4 and S1
├── results/                       # Structured CSV tables, SUMMARY_TABLES.md, and consistency manifest
├── tests/                         # 29 mathematical invariant unit tests and AnnData quickstart test
├── manuscript/elsevier_cbc/       # LaTeX source for Elsevier Computational Biology and Chemistry manuscript
├── pyproject.toml                 # Package metadata and dependencies
├── CITATION.cff                   # Machine-readable citation metadata
├── reproduce.py                   # Unified reproduction entry point
└── LICENSE                        # MIT License
```

---

## Author, Funding, and License

- **Author:** Shuo She (MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, Changsha 410081, China)
- **ORCID:** [0009-0003-9446-9618](https://orcid.org/0009-0003-9446-9618)
- **Contact:** `shuoshe@hunnu.edu.cn`
- **Funding:** Hunan Provincial College Students' Innovation Training Program (Project No. 202610542114)
- **License:** MIT License (see `LICENSE`)
