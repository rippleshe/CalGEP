"""Automated unit, edge-case, portability, and deliverable audit suite for CalGEP."""

from __future__ import annotations

import argparse
import glob
import os
import py_compile
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import nnls

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import (
    build_reference_sketch,
    compute_novelty_score,
    compute_relative_novelty_score,
    fit_calgep,
    fit_calgep_anndata,
    fit_nnls_batch,
    generate_openset_dataset,
    sketch_mean_vector,
    spectral_novelty_gate,
)
from benchmarks.lib import (
    CANONICAL_SALM,
    count_marker_hits,
    eval_centered_ols_with_shift,
    eval_knn_anomaly_scores,
    eval_unsupervised_anomaly_prauc,
    fit_fixed_h_mcr_als,
    fit_inmf_liger,
    fit_scpnmf,
    get_peak_rss_mb,
    has_optional_package,
    reference_q_residual_gate,
    res_path,
    safe_ols,
)

EXPECTED_FIGURES = [
    "Fig1_method_tradeoffs",
    "Fig2_pbmc_rescue",
    "Fig3_crosstissue_discovery",
    "Fig4_crispr_validation",
    "FigS1_calibration_boundary",
    "FigS2_breaking_points",
]

EXPECTED_BENCHMARKS = [
    "benchmarks/chemometrics_spectra_audit.py",
    "benchmarks/synthetic_stress_audit.py",
    "benchmarks/theory_verification.py",
    "benchmarks/null_and_donor_calibration.py",
    "benchmarks/fair_unified_baselines.py",
    "benchmarks/leakage_and_harmony.py",
    "benchmarks/biology_and_signed_readout.py",
    "benchmarks/ablations_and_prevalence.py",
    "benchmarks/cpu_sparse_scaling.py",
    "benchmarks/donor_gate_and_repair_audits.py",
    "benchmarks/qc_boundary_stress.py",
]


def test_cholesky_nnls_equivalence():
    rng = np.random.default_rng(0)
    H = rng.uniform(0.0, 1.0, size=(10, 200))
    X = rng.uniform(0.0, 2.0, size=(50, 200))
    C_fast = fit_nnls_batch(X, H)
    C_ref = np.zeros_like(C_fast)
    for i in range(X.shape[0]):
        C_ref[i], _ = nnls(H.T, X[i])
    max_err = float(np.max(np.abs(C_fast - C_ref)))
    assert max_err < 1e-10, f"Cholesky NNLS mismatch: {max_err}"
    print(f"[PASS] Cholesky NNLS exact equivalence (max_err={max_err:.2e})")


def test_sparse_and_float32_equivalence():
    d = generate_openset_dataset(n_ref=300, n_query=200, n_genes=300, k_ref=5, k_new=1, seed=7)
    H_ref = d["H_ref_log"]
    C_rr = fit_nnls_batch(d["X_ref"], H_ref)
    sketch = build_reference_sketch(d["X_ref"], H_ref, C_ref=C_rr, seed=7)

    res_dense = fit_calgep(d["X_query"], H_ref, ref_sketch=sketch, k_max=3, n_draws=60, seed=7)
    X_csr = sparse.csr_matrix(d["X_query"].astype(np.float32))
    res_sparse = fit_calgep(
        X_csr, H_ref.astype(np.float32), ref_sketch=sketch, k_max=3, n_draws=60, seed=7
    )
    assert res_sparse["k_new"] == res_dense["k_new"] == 1
    assert np.allclose(res_sparse["C_new"], res_dense["C_new"], atol=1e-4, rtol=1e-3)
    assert np.allclose(res_sparse["H_new"], res_dense["H_new"], atol=1e-4, rtol=1e-3)
    print("[PASS] scipy.sparse csr_matrix (float32) matches dense float64 with ReferenceSketch")


def test_input_validation_and_edge_cases():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.0, 1.0, size=(30, 20))
    H = rng.uniform(0.0, 1.0, size=(4, 20))

    def _expect_value_error(fn, label):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"Expected ValueError for {label}")

    _expect_value_error(lambda: fit_calgep(X[:, :10], H), "gene dim mismatch")
    _expect_value_error(lambda: fit_calgep(X.ravel(), H), "1D X_query")
    X_neg = X.copy()
    X_neg[0, 0] = -0.5
    _expect_value_error(lambda: fit_calgep(X_neg, H), "negative X_query")
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    _expect_value_error(lambda: fit_calgep(X_nan, H), "NaN X_query")
    _expect_value_error(lambda: fit_calgep(X, H, alpha=0.0, allow_perm_fallback=True), "alpha <= 0")
    _expect_value_error(lambda: fit_calgep(X, H, alpha=1.0, allow_perm_fallback=True), "alpha >= 1")
    _expect_value_error(lambda: fit_calgep(X, H, k_max=0), "k_max < 1")
    _expect_value_error(lambda: fit_calgep(X, H, ortho_beta=-0.1, allow_perm_fallback=True), "ortho_beta < 0")
    _expect_value_error(lambda: fit_calgep(X, H, n_neighbors=0, allow_perm_fallback=True), "n_neighbors < 1")
    _expect_value_error(lambda: fit_calgep(X[:1, :], H), "n_q < 2")
    _expect_value_error(lambda: build_reference_sketch(R_ref=rng.normal(size=(1, 20))), "n_ref < 2")
    _expect_value_error(lambda: fit_calgep(X, H, ref_mean=np.zeros(5)), "bad ref_mean length")
    bad_mu = np.zeros(X.shape[1])
    bad_mu[0] = np.nan
    _expect_value_error(lambda: fit_calgep(X, H, ref_mean=bad_mu), "NaN ref_mean")
    _expect_value_error(
        lambda: fit_calgep(X, H, R_ref=rng.normal(size=(20, 20)), query_donors=np.zeros(5)),
        "query_donors length mismatch",
    )
    print("[PASS] Input validation catches all malformed/degenerate inputs")


def test_calgep_null_novel_and_invariants():
    d_null = generate_openset_dataset(n_ref=600, n_query=400, n_genes=300, k_ref=6, k_new=0, seed=42)
    H_ref = d_null["H_ref_log"]
    C_rr = fit_nnls_batch(d_null["X_ref"], H_ref)
    sketch_null = build_reference_sketch(sparse.csr_matrix(d_null["X_ref"]), H_ref, C_ref=C_rr, seed=42)
    sketch_unif = build_reference_sketch(sparse.csr_matrix(d_null["X_ref"]), H_ref, C_ref=C_rr, enable_usage_matching=False, seed=42)
    assert "X_ref" not in sketch_null and "R_ref" not in sketch_null
    assert sketch_null["match_features"] is not None and sketch_unif["match_features"] is None
    res_null = fit_calgep(d_null["X_query"], H_ref, ref_sketch=sketch_null, k_max=4, n_draws=100, alpha=0.01, seed=42)
    assert res_null["k_new"] == 0, f"Expected k_new=0 on Null, got {res_null['k_new']}"
    assert res_null["n_iter_used"] == 0
    assert np.all(res_null["C_ref"] >= 0.0)
    print("[PASS] Multinomial-Gram ReferenceSketch returns k_new=0 on synthetic Null without single-cell storage")

    d_nov = generate_openset_dataset(n_ref=600, n_query=400, n_genes=300, k_ref=6, k_new=1, overlap_frac=0.5, seed=42)
    H_ref = d_nov["H_ref_log"]
    C_rr = fit_nnls_batch(d_nov["X_ref"], H_ref)
    sketch_nov = build_reference_sketch(sparse.csr_matrix(d_nov["X_ref"]), H_ref, C_ref=C_rr, seed=42)
    res_nov = fit_calgep(d_nov["X_query"], H_ref, ref_sketch=sketch_nov, k_max=4, n_draws=100, alpha=0.01, seed=42)
    assert res_nov["k_new"] == 1, f"Expected k_new=1 on Novel, got {res_nov['k_new']}"
    assert np.all(res_nov["C_ref"] >= 0.0) and np.all(res_nov["C_new"] >= 0.0) and np.all(res_nov["H_new"] >= 0.0)
    assert np.all(np.isfinite(res_nov["H_new"])) and res_nov["H_signed"].shape == res_nov["H_new"].shape
    h_norms = np.linalg.norm(res_nov["H_new"], axis=1)
    assert np.allclose(h_norms, 1.0, atol=1e-10), f"H_new rows not unit-normalized: {h_norms}"
    assert 0 < res_nov["n_iter_used"] <= 35
    r = float(np.corrcoef(res_nov["C_new"][:, 0], d_nov["C_new_true"][:, 0])[0, 1])
    assert r > 0.90, f"Low novel usage correlation: {r:.3f}"
    print(f"[PASS] RefCal-Gate + Non-Negative HALS recovers k_new=1 (r={r:.4f}, H_new>=0, ||H_new||_2=1.0, iters={res_nov['n_iter_used']})")

    shift = np.zeros(d_null["X_query"].shape[1])
    shift[:20] = 3.0
    X_unif = d_null["X_query"] + shift[None, :]
    res_unif = fit_calgep(X_unif, d_null["H_ref_log"], ref_sketch=sketch_null, k_max=4, n_draws=100, alpha=0.01, seed=42)
    assert res_unif["k_new"] == 1, f"Expected k_new=1 on 100%-uniform shift, got {res_unif['k_new']}"
    cos_shift = abs(float((res_unif["H_new"][0] @ shift) / (np.linalg.norm(shift) + 1e-12)))
    assert cos_shift > 0.90, f"Low 100%-uniform shift spectrum cosine: {cos_shift:.3f}"
    print(f"[PASS] Reference-mean centering detects 100%-uniform shift (k_new=1, |cos|={cos_shift:.4f})")

    try:
        fit_calgep(d_nov["X_query"], H_ref, R_ref=None, k_max=4, n_draws=20, seed=42)
        raise AssertionError("Expected ValueError when R_ref=None and allow_perm_fallback=False")
    except ValueError:
        pass
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_fb = fit_calgep(
            d_nov["X_query"], H_ref, R_ref=None, allow_perm_fallback=True, k_max=4, n_draws=10, seed=42
        )
        assert len(caught) >= 1 and issubclass(caught[0].category, UserWarning)
    assert res_fb["k_new"] >= 1, "Opt-in PermGate fallback failed to detect strong synthetic novel program"
    print(f"[PASS] Silent PermGate fallback blocked by default; opt-in warns & works (k_new={res_fb['k_new']})")


def test_high_magnitude_singular_H_and_synthetic_guard():
    rng = np.random.default_rng(123)
    H_base = rng.uniform(0.0, 1e4, size=(4, 100))
    H_sing = np.vstack([H_base, H_base[0:1]])
    X = rng.uniform(0.0, 1e4, size=(20, 100))
    C = fit_nnls_batch(X, H_sing)
    assert C.shape == (20, 5) and np.all(np.isfinite(C)) and np.all(C >= 0.0)
    try:
        generate_openset_dataset(n_genes=100, k_ref=8, k_new=1)
        raise AssertionError("Expected ValueError for too-small n_genes")
    except ValueError:
        pass
    print("[PASS] High-magnitude singular H Cholesky fallback & synthetic n_genes guard")


def test_usage_matched_refcal_composition_shift():
    rng = np.random.default_rng(2026)
    n_ref, g, k_ref = 600, 120, 4
    H_ref = rng.uniform(0.0, 1.0, size=(k_ref, g))
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    n0 = 150
    C_ref = np.zeros((n_ref, k_ref))
    C_ref[:n0, 0] = rng.uniform(1.5, 2.5, size=n0)
    C_ref[n0:, 1:] = rng.uniform(0.3, 1.0, size=(n_ref - n0, k_ref - 1))
    v_sub = rng.normal(0.0, 1.0, size=(1, g))
    v_sub /= np.linalg.norm(v_sub)
    R_noise = rng.normal(0.0, 0.08, size=(n_ref, g))
    R_noise[:n0] += rng.normal(0.0, 0.6, size=(n0, 1)) @ v_sub
    X_ref = np.maximum(C_ref @ H_ref + R_noise, 0.0)
    C_ref_fit = fit_nnls_batch(X_ref, H_ref)
    R_ref = X_ref - C_ref_fit @ H_ref

    n_q = 150
    C_q_true = np.zeros((n_q, k_ref))
    C_q_true[:, 0] = rng.uniform(1.5, 2.5, size=n_q)
    Rq_noise = rng.normal(0.0, 0.08, size=(n_q, g)) + rng.normal(0.0, 0.6, size=(n_q, 1)) @ v_sub
    X_q = np.maximum(C_q_true @ H_ref + Rq_noise, 0.0)

    res_m = fit_calgep(X_q, H_ref, R_ref=R_ref, C_ref_ref=C_ref_fit, k_max=4, n_draws=100, alpha=0.01, seed=0)
    assert res_m["k_new"] == 0, f"Usage-matched RefCal falsely triggered k_new={res_m['k_new']} on composition shift"
    try:
        fit_calgep(X_q, H_ref, R_ref=R_ref, C_ref_ref=C_ref_fit[:-5])
        raise AssertionError("Expected ValueError for C_ref_ref/R_ref row mismatch")
    except ValueError:
        pass
    w_one = np.zeros(n_ref, dtype=np.float64)
    w_one[0] = 1.0
    k_deg, _, _, _ = spectral_novelty_gate(
        X_q - fit_nnls_batch(X_q, H_ref) @ H_ref, R_ref=R_ref, ref_weights=w_one, k_max=3, n_draws=40, seed=0
    )
    assert k_deg >= 0
    print("[PASS] Usage-matched RefCal (C_ref_ref) holds k_new=0 on composition shift & handles n_pos=1 safely")


def test_donor_block_single_and_multi_query():
    rng = np.random.default_rng(77)
    n_donors, per_d, g, k_ref = 5, 80, 100, 4
    n_ref = n_donors * per_d
    H_ref = rng.uniform(0.0, 1.0, size=(k_ref, g))
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    C_ref = rng.uniform(0.2, 1.5, size=(n_ref, k_ref))
    donors = np.repeat(np.arange(n_donors), per_d)
    R_noise = rng.normal(0.0, 0.08, size=(n_ref, g))
    for d in range(n_donors):
        R_noise[donors == d] += rng.normal(0.0, 0.25, size=(1, g))
    X_ref = np.maximum(C_ref @ H_ref + R_noise, 0.0)
    C_ref_fit = fit_nnls_batch(X_ref, H_ref)
    sketch_db = build_reference_sketch(X_ref, H_ref, C_ref=C_ref_fit, ref_donors=donors, seed=0)
    assert "donor_codes" in sketch_db and "G_perp_donor" in sketch_db and len(sketch_db["donor_ids"]) == n_donors

    n_q = 80
    C_q = rng.uniform(0.2, 1.5, size=(n_q, k_ref))
    X_q_null = np.maximum(C_q @ H_ref + rng.normal(0.0, 0.08, size=(n_q, g)) + rng.normal(0.0, 0.22, size=(1, g)), 0.0)
    res_db = fit_calgep(
        sparse.csr_matrix(X_q_null), H_ref, ref_sketch=sketch_db, k_max=3, n_draws=100, alpha=0.01, seed=0,
    )
    assert res_db["k_new"] == 0, f"Donor-Block RefCal falsely triggered k={res_db['k_new']} on unseen donor"

    X_q_2d = np.vstack([
        np.maximum(C_q @ H_ref + rng.normal(0.0, 0.08, size=(n_q, g)) + rng.normal(0.0, 0.22, size=(1, g)), 0.0),
        np.maximum(C_q @ H_ref + rng.normal(0.0, 0.08, size=(n_q, g)) + rng.normal(0.0, 0.22, size=(1, g)), 0.0),
    ])
    q_donors = np.array(["qA"] * n_q + ["qB"] * n_q)
    res_db_2d = fit_calgep(
        sparse.csr_matrix(X_q_2d), H_ref, ref_sketch=sketch_db, query_donors=q_donors, k_max=3, n_draws=100, alpha=0.01, seed=0,
    )
    assert res_db_2d["k_new"] == 0, f"Multi-donor query block falsely triggered k={res_db_2d['k_new']}"

    v_pert = np.zeros((1, g))
    v_pert[0, :20] = 2.0
    X_q_pert = np.maximum(X_q_null + rng.uniform(0.8, 1.4, size=(n_q, 1)) @ v_pert, 0.0)
    res_db_p = fit_calgep(
        sparse.csr_matrix(X_q_pert), H_ref, ref_sketch=sketch_db, k_max=3, n_draws=100, alpha=0.01, seed=0,
    )
    assert res_db_p["k_new"] >= 1, "Donor-Block RefCal missed strong biological perturbation"
    print("[PASS] Donor-Block ReferenceSketch holds k_new=0 on single/multi-donor nulls and detects perturbation")


def test_multinomial_gram_size_invariance():
    rng = np.random.default_rng(314)
    n_ref, n_q, g = 450, 500, 800
    R_bulk = rng.normal(0.0, 0.25, size=(n_ref, g))
    w_vec = np.zeros(n_ref, dtype=np.float64)
    w_vec[:100] = 0.92 / 100.0
    w_vec[100:] = 0.08 / (n_ref - 100)
    mu_ref = w_vec @ R_bulk
    sketch = build_reference_sketch(R_ref=R_bulk, rank=32, seed=7)

    n_eff = int(np.floor(1.0 / float(np.sum(w_vec * w_vec))))
    assert n_eff < n_q
    # Fresh independent cells drawn from the same bulk distribution (not cloned duplicates)
    q_null = np.random.default_rng(99).normal(0.0, 0.25, size=(n_q, g))
    R_c = q_null - mu_ref[None, :]
    k_null, s_q, tau_gram, _ = spectral_novelty_gate(
        R_c, ref_sketch=sketch, ref_weights=w_vec, k_max=3, n_draws=120, alpha=0.01, seed=7
    )
    w_idx = rng.choice(n_ref, size=n_eff, replace=True, p=w_vec)
    raw_s1_sub = float(np.linalg.svd(R_bulk[w_idx] - mu_ref[None, :], compute_uv=False)[0])
    naive_tau = 1.15 * raw_s1_sub * np.sqrt(n_q / n_eff)
    assert k_null == 0 and tau_gram < 0.90 * naive_tau, (
        f"Expected k_null=0 and gram tau {tau_gram:.2f} < 0.9*naive {naive_tau:.2f}"
    )
    assert float(s_q[0]) <= tau_gram <= 1.50 * float(s_q[0]), (
        f"Expected tight coverage of s1={s_q[0]:.2f}, got tau={tau_gram:.2f}"
    )
    print(f"[PASS] Multinomial-Gram + BBP null ({tau_gram:.2f}) bounds query s1 ({s_q[0]:.2f}) without sqrt(n_q/n_eff) blowup ({naive_tau:.2f})")


def test_signed_readout_resilient_to_loss_of_function():
    rng = np.random.default_rng(2027)
    n_ref, n_q, g, k_ref = 300, 240, 180, 4
    H_ref = rng.uniform(0.02, 0.25, size=(k_ref, g))
    H_ref[0, :35] += 1.4
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    C_ref = rng.uniform(1.5, 4.0, size=(n_ref, k_ref))
    X_ref = np.maximum(C_ref @ H_ref + rng.normal(0.0, 0.08, size=(n_ref, g)), 0.0)
    sketch = build_reference_sketch(X_ref, H_ref, seed=0)

    C_q = rng.uniform(1.5, 4.0, size=(n_q, k_ref))
    y_ko = np.zeros(n_q, dtype=int)
    y_ko[: n_q // 2] = 1
    X_q = C_q @ H_ref
    X_q[y_ko == 1, :35] *= 0.15
    X_q[y_ko == 1, 35:55] += 0.9
    X_q = np.maximum(X_q + rng.normal(0.0, 0.08, size=(n_q, g)), 0.0)

    res = fit_calgep(X_q, H_ref, ref_sketch=sketch, k_max=4, n_draws=100, alpha=0.01, seed=0)
    assert res["k_new"] >= 1, "LOF perturbation was not detected"
    gt_diff = X_q[y_ko == 1].mean(axis=0) - X_q[y_ko == 0].mean(axis=0)
    w_sig = res["C_new"].mean(axis=0) @ res["H_signed"]
    r_sig = float(abs(np.corrcoef(w_sig, gt_diff)[0, 1]))
    assert r_sig >= 0.88, f"Expected Stage-3 R0 OLS readout |r|>=0.88, got {r_sig:.3f}"

    C_ref0 = fit_nnls_batch(X_q, H_ref)
    R_0 = (X_q - C_ref0 @ H_ref) - res["mu_ref"][None, :]
    H_check = safe_ols(res["C_new"], R_0)
    diff_r0 = float(np.max(np.abs(res["H_signed"] - H_check)))
    assert diff_r0 < 1e-8, f"H_signed diverged from Stage-1 R_0 residual OLS: {diff_r0}"
    print(f"[PASS] Stage-3 Non-Negative HALS + R0 OLS recovers LOF signed DE (|r|={r_sig:.3f}, diff={diff_r0:.1e})")


def test_cross_platform_rss_and_package_hygiene():
    rss = get_peak_rss_mb()
    assert np.isfinite(rss) and rss > 1.0, f"Invalid peak RSS value: {rss}"
    assert not (REPO_ROOT / "src").exists(), "Stale src/ package directory should remain removed"
    assert not (REPO_ROOT / "calgep" / "benchmarks.py").exists(), "Benchmark monolith must stay outside calgep/ library"
    for pkg in ("numpy", "scipy", "sklearn"):
        assert has_optional_package(pkg), f"Core dependency missing: {pkg}"
    for opt_pkg in ("pandas", "anndata"):
        assert isinstance(has_optional_package(opt_pkg), bool)
    print(f"[PASS] Cross-platform get_peak_rss_mb()={rss:.1f} MiB & clean calgep/ vs benchmarks/lib/ boundary verified")


def test_strict_disjoint_split_and_centered_ols_invariants():
    rng = np.random.default_rng(2027)
    # 1. Case-insensitive mouse marker matching
    mouse_genes = ["Reg3g", "Reg3b", "Lcn2", "Stat1", "Actb"]
    hits = count_marker_hits(mouse_genes, CANONICAL_SALM)
    assert hits == 4.0, f"Expected 4.0 case-insensitive Salmonella hits, got {hits}"

    # 2. Centered OLS recovers biological signal while rejecting pure batch-constant leakage
    n_tr, n_q, d, g = 200, 300, 5, 80
    Z_tr = rng.normal(0.0, 1.0, size=(n_tr, d))
    y_q = np.array([0] * (n_q // 2) + [1] * (n_q - n_q // 2))
    Z_q = rng.normal(0.0, 1.0, size=(n_q, d))
    Z_q[:, 0] += 3.0 * y_q + 5.0  # signal on axis 0 + large global offset
    H_true = rng.normal(0.0, 1.0, size=(1, g))
    true_de = H_true[0] * 3.0
    Xq_log = rng.normal(0.0, 0.1, size=(n_q, g)) + (3.0 * y_q)[:, None] * H_true + 2.0
    H_ols, shift_vec = eval_centered_ols_with_shift(Z_tr, Z_q, Xq_log)
    r_sig = abs(float(np.corrcoef((shift_vec @ H_ols).ravel(), true_de)[0, 1]))
    assert r_sig > 0.90, f"Centered OLS + shift failed to recover latent biological signal: r={r_sig:.3f}"

    # Constant-offset batch-only trap: Z_blind encodes background variation (orthog to y_q) + pure batch shift 8.0 on axis 0.
    # Centered OLS must put zero weight on axis 0 (r_const == 0.0), whereas naive ref-centered OLS without intercept cheats (r_trap > 0.9).
    H_bg = rng.normal(0.0, 1.0, size=(d - 1, g))
    H_bg -= (H_bg @ H_true.T) / (H_true @ H_true.T) * H_true  # orthogonal to true_de
    Z_bg = rng.normal(0.0, 1.5, size=(n_q, d - 1))
    Xq_realistic = Xq_log + Z_bg @ H_bg + rng.normal(0.0, 0.8, size=(n_q, g))
    Z_const_trap = np.hstack([np.full((n_q, 1), 8.0), Z_bg])
    H_blind, shift_blind = eval_centered_ols_with_shift(Z_tr, Z_const_trap, Xq_realistic)
    r_blind = abs(float(np.corrcoef((shift_blind @ H_blind).ravel(), true_de)[0, 1]))
    assert r_blind < 0.25, f"Centered OLS + shift leaked constant batch offset: r={r_blind:.3f}"
    # Verify naive no-intercept ref-centering falls into the constant-offset trap on the same Z_const_trap
    H_trap = safe_ols(Z_const_trap - Z_tr.mean(axis=0, keepdims=True), Xq_realistic - np.full((1, g), 2.0))
    r_trap = abs(float(np.corrcoef((shift_blind @ H_trap).ravel(), true_de)[0, 1]))
    assert r_trap > 0.90, f"Expected naive uncentered ref-OLS trap > 0.90, got {r_trap:.3f}"

    # 3. Unsupervised kNN anomaly score separates perturbed cells on multi-modal healthy clusters
    Z_ref_mm = np.vstack([rng.normal(-3.0, 0.3, size=(100, d)), rng.normal(3.0, 0.3, size=(100, d))])
    Z_eval_mm = np.vstack([
        rng.normal(-3.0, 0.3, size=(40, d)),
        rng.normal(3.0, 0.3, size=(40, d)),
        rng.normal(0.0, 0.3, size=(40, d)) + 6.0,
    ])
    y_mm = np.array([0] * 80 + [1] * 40)
    ap_knn = eval_unsupervised_anomaly_prauc(eval_knn_anomaly_scores(Z_ref_mm, Z_eval_mm, n_neighbors=10), y_mm)
    assert ap_knn > 0.98, f"Expected multi-modal kNN anomaly PR-AUC > 0.98, got {ap_knn:.3f}"

    # 4. iNMF preserves full X_ref when n_ref > n_q and returns symmetric C_q_nnls
    H_ref = rng.uniform(0.1, 1.0, size=(3, g))
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    X_ref_full = np.maximum(rng.uniform(0.1, 1.0, size=(120, 3)) @ H_ref + rng.normal(0.0, 0.05, size=(120, g)), 0.0)
    X_q_small = np.maximum(rng.uniform(0.1, 1.0, size=(60, 3)) @ H_ref + rng.normal(0.0, 0.05, size=(60, g)), 0.0)
    res_i = fit_inmf_liger(X_ref_full, X_q_small, H_ref, k_extra=1, n_iter=15, seed=0)
    assert res_i["C_q_nnls"].shape == (60, 4) and res_i["V_r"].shape == (4, g)
    print(f"[PASS] Case-insensitive markers, intercept-safe centered OLS (r={r_sig:.3f}, trap={r_blind:.3f}), kNN AP={ap_knn:.3f} & full-ref iNMF verified")


def test_shared_grand_mean_donor_block_and_scpnmf():
    rng = np.random.default_rng(2028)
    # 1. Multi-donor query with D_q > D_ref: shared reference grand-mean error must hold 0 FP on null and detect true GEP
    n_ref_d, n_q_d, n_per, g, k_ref = 4, 6, 60, 120, 4
    H_ref = rng.uniform(0.05, 0.4, size=(k_ref, g))
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    donor_effects = rng.normal(0.0, 0.12, size=(n_ref_d + n_q_d, g))
    X_ref_list, d_ref_list = [], []
    for d_idx in range(n_ref_d):
        C_d = rng.uniform(0.5, 2.0, size=(n_per, k_ref))
        X_d = np.maximum(C_d @ H_ref + donor_effects[d_idx][None, :] + rng.normal(0.0, 0.08, size=(n_per, g)), 0.0)
        X_ref_list.append(X_d)
        d_ref_list.extend([f"ref_{d_idx}"] * n_per)
    X_ref = np.vstack(X_ref_list)
    d_ref = np.array(d_ref_list)
    sk = build_reference_sketch(X_ref, H_ref, ref_donors=d_ref, seed=0)

    X_q_list, d_q_list = [], []
    for d_idx in range(n_q_d):
        C_d = rng.uniform(0.5, 2.0, size=(n_per, k_ref))
        X_d = np.maximum(C_d @ H_ref + donor_effects[n_ref_d + d_idx][None, :] + rng.normal(0.0, 0.08, size=(n_per, g)), 0.0)
        X_q_list.append(X_d)
        d_q_list.extend([f"q_{d_idx}"] * n_per)
    X_q_null = np.vstack(X_q_list)
    d_q = np.array(d_q_list)
    res_null = fit_calgep(X_q_null, H_ref, ref_sketch=sk, query_donors=d_q, n_draws=120, alpha=0.01, seed=0)
    assert res_null["k_new"] == 0, f"Expected k_new=0 on multi-donor null (Dq={n_q_d} > D={n_ref_d}), got {res_null['k_new']}"

    h_novel = np.zeros(g, dtype=np.float64)
    h_novel[:25] = 1.0
    h_novel /= np.linalg.norm(h_novel)
    X_q_pert = X_q_null.copy()
    X_q_pert[: len(X_q_pert) // 2] += rng.uniform(2.5, 4.0, size=(len(X_q_pert) // 2, 1)) * h_novel[None, :]
    res_pert = fit_calgep(X_q_pert, H_ref, ref_sketch=sk, query_donors=d_q, n_draws=120, alpha=0.01, seed=0)
    assert res_pert["k_new"] >= 1, "Expected multi-donor novel GEP to be detected"

    # 2. Small query batch (n_q < k_ref) must not crash fit_calgep default k_max
    res_tiny = fit_calgep(X_q_null[:3], H_ref, ref_sketch=sk, n_draws=40, alpha=0.01, seed=0)
    assert res_tiny["C_ref"].shape == (3, k_ref)

    # 3. scPNMF Yang-Oja square-root damped update maintains bounded projection norm & low recon error
    res_p = fit_scpnmf(X_ref, X_ref[:60], X_q_pert[:60], k_ref=k_ref, k_extra=1, n_iter=60, seed=0)
    W_p = res_p["W"].T
    wt_w = W_p.T @ W_p
    rel_recon = float(np.linalg.norm(X_ref - (X_ref @ W_p) @ W_p.T) / max(np.linalg.norm(X_ref), 1e-12))
    max_sv_w = float(np.linalg.svd(W_p, compute_uv=False)[0])
    assert np.all(np.diag(wt_w) > 0.2) and np.all(np.diag(wt_w) < 1.2) and max_sv_w < 1.15, (
        f"Unexpected scPNMF spectrum: diag(W^TW)={np.diag(wt_w)}, max_sv={max_sv_w:.3f}"
    )
    assert rel_recon < 0.60, f"scPNMF reconstruction diverged: rel_recon={rel_recon:.3f}"
    print(f"[PASS] Shared grand-mean Donor-Block (Dq={n_q_d}>D={n_ref_d}: null k=0, pert k={res_pert['k_new']}), tiny n_q & scPNMF verified")


def test_ortho_hals_monotonic_and_tiny_donor():
    from calgep.core import _fast_anchored_obj, _spectral_norm_ref

    d = generate_openset_dataset(n_ref=360, n_query=260, n_genes=400, k_ref=6, k_new=2, overlap_frac=0.45, seed=7)
    X_q, H_ref = d["X_query"], d["H_ref_log"]  # deliberately unnormalized H_ref
    sk = build_reference_sketch(d["X_ref"], H_ref, seed=7)
    x_sq = float(np.sum(X_q * X_q))
    H_bar = _spectral_norm_ref(H_ref)
    objs = []
    for n_it in range(1, 16):
        res = fit_calgep(X_q, H_ref, ref_sketch=sk, ortho_beta=1.0, n_iter=n_it, tol=0.0, seed=7)
        Cr, Cn, Hn = res["C_ref"], res["C_new"], res["H_new"]
        objs.append(
            _fast_anchored_obj(x_sq, Cr, Cn, X_q @ H_ref.T, X_q @ Hn.T, H_ref @ H_ref.T, H_ref @ Hn.T, Hn @ Hn.T, 1.0, H_bar @ Hn.T)
        )
    max_inc = float(np.diff(objs).max())
    assert max_inc <= 1e-9, f"Ortho-HALS objective increased: max_inc={max_inc:.3e}"

    donors = np.array(["d0"] * 160 + ["d1"] * 160 + ["tiny"] * 40)
    with warnings.catch_warnings(record=True) as caught_small_d:
        warnings.simplefilter("always")
        sk_tiny = build_reference_sketch(d["X_ref"], H_ref, ref_donors=donors, min_donor_cells=50, seed=7)
        assert any("D=2" in str(w.message) for w in caught_small_d), "Expected small-D Donor-Block UserWarning"
    assert int(np.sum(sk_tiny["donor_codes"] == -1)) == 40
    assert "donor_leverage" in sk_tiny and np.isclose(sk_tiny["donor_leverage"].sum(), 1.0)
    res_tiny = fit_calgep(X_q, H_ref, ref_sketch=sk_tiny, seed=7)
    assert res_tiny["k_new"] >= 1 and np.isfinite(res_tiny["null_threshold"])
    print(f"[PASS] Scale-invariant ortho-HALS monotonic descent (max_inc={max_inc:.2e}) & tiny-donor exclusion verified")


def test_anndata_adapter():
    if not has_optional_package("anndata"):
        print("[SKIP] AnnData adapter test skipped (optional package 'anndata' not installed)")
        return
    import anndata as ad

    d = generate_openset_dataset(n_ref=360, n_query=240, n_genes=320, k_ref=5, k_new=1, overlap_frac=0.3, seed=19)
    H_ref = d["H_ref_log"]
    ref_genes = np.array([f"GENE_{i:04d}" for i in range(H_ref.shape[1])], dtype=str)
    sk = build_reference_sketch(d["X_ref"], H_ref, seed=19)

    # 1. Shuffled query gene order alignment via fit_calgep_anndata
    rng = np.random.default_rng(19)
    perm_cols = rng.permutation(H_ref.shape[1])
    ad_q = ad.AnnData(
        X=sparse.csr_matrix(d["X_query"][:, perm_cols]),
        var=dict(index=ref_genes[perm_cols]),
        obs=dict(donor=np.tile(["D1", "D2", "D3", "D4"], d["X_query"].shape[0] // 4)),
    )
    ad_q.var_names = ref_genes[perm_cols]
    res_ad = fit_calgep_anndata(ad_q, H_ref, ref_genes, ref_sketch=sk, donor_key="donor", k_max=3, n_draws=60, seed=19)
    assert res_ad["k_new"] == 1 and res_ad["matched_gene_frac"] == 1.0
    assert "X_calgep_ref" in ad_q.obsm and "X_calgep_new" in ad_q.obsm and "calgep" in ad_q.uns

    # 2. Contract guards: negative z-scored matrix rejected, raw counts warn
    ad_neg = ad.AnnData(X=d["X_query"] - 1.0)
    ad_neg.var_names = ref_genes
    try:
        fit_calgep_anndata(ad_neg, H_ref, ref_genes, ref_sketch=sk, k_max=3, n_draws=20, seed=19)
        raise AssertionError("Expected ValueError for negative z-scored AnnData")
    except ValueError:
        pass

    ad_cnt = ad.AnnData(X=np.rint(np.expm1(d["X_query"]) * 5.0))
    ad_cnt.var_names = ref_genes
    with warnings.catch_warnings(record=True) as caught_cnt:
        warnings.simplefilter("always")
        fit_calgep_anndata(ad_cnt, H_ref, ref_genes, ref_sketch=sk, k_max=3, n_draws=20, seed=19)
        assert any("integer counts" in str(w.message) for w in caught_cnt), "Expected raw-count UserWarning"
    print("[PASS] AnnData contract adapter (gene alignment + negative/raw-count guards) verified")


def test_conic_transfer_strict_penalty_and_sparse_gram_equivalence():
    from calgep.core import _fast_anchored_obj, _multinomial_null_s1, _spectral_norm_ref
    from benchmarks.lib import screenot_k

    # 1. Verify exact analytical Delta-J(eps) > 0 under admissible reference-to-novel conic transfer (Proposition S2)
    rng = np.random.default_rng(2029)
    n, g, k_ref, k_new = 80, 120, 4, 2
    H_ref = rng.uniform(0.05, 1.0, size=(k_ref, g))
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    H_bar = _spectral_norm_ref(H_ref)
    H_new = rng.uniform(0.05, 1.0, size=(k_new, g))
    H_new /= np.linalg.norm(H_new, axis=1, keepdims=True)
    C_ref = rng.uniform(1.0, 3.0, size=(n, k_ref))
    C_new = rng.uniform(0.1, 0.6, size=(n, k_new))
    X = C_ref @ H_ref + C_new @ H_new + rng.normal(0.0, 0.05, size=(n, g))
    x_sq = float(np.sum(X * X))

    def _obj2(Cr, Cn, Hn):
        return _fast_anchored_obj(
            x_sq, Cr, Cn, X @ H_ref.T, X @ Hn.T, H_ref @ H_ref.T, H_ref @ Hn.T, Hn @ Hn.T, 1.0, H_bar @ Hn.T
        )

    eps = 0.2
    k_idx, m_idx = 0, 0
    C_ref_s = C_ref.copy()
    H_new_s = H_new.copy()
    C_ref_s[:, k_idx] -= eps * C_new[:, m_idx]
    H_new_s[m_idx] += eps * H_ref[k_idx]
    assert np.all(C_ref_s >= 0.0) and np.all(H_new_s >= 0.0)
    num_delta = _obj2(C_ref_s, C_new, H_new_s) - _obj2(C_ref, C_new, H_new)
    hh_r = H_bar @ H_ref[k_idx]
    hh_m = H_bar @ H_new[m_idx]
    ana_delta = float(np.dot(C_new[:, m_idx], C_new[:, m_idx])) * (
        2.0 * eps * float(np.dot(hh_m, hh_r)) + (eps ** 2) * float(np.dot(hh_r, hh_r))
    )
    assert ana_delta > 0.0 and abs(num_delta - ana_delta) < 1e-10, (
        f"Conic transfer Delta-J mismatch: num={num_delta:.6e}, ana={ana_delta:.6e}"
    )

    # 2. Verify sparse-sliced Multinomial-Gram r x r update matches dense full-row Gram to < 1e-12
    Z_c = rng.normal(0.0, 1.0, size=(200, 16))
    w_vec = np.zeros(200, dtype=np.float64)
    w_vec[:50] = 1.0 / 50.0
    e_perp_w = 1.25
    s_fast = _multinomial_null_s1(Z_c, w_vec, 60, 50, e_perp_w, 30, np.random.default_rng(99))
    rng_ref = np.random.default_rng(99)
    s_dense = np.empty(30, dtype=np.float64)
    e_sc = np.sqrt(e_perp_w * (1.0 + 60.0 / 50.0))
    for b in range(30):
        m_q = rng_ref.multinomial(60, w_vec).astype(np.float64)
        m_r = rng_ref.multinomial(50, w_vec).astype(np.float64)
        z_sum = m_q @ Z_c
        d_mu = (m_r @ Z_c) / 50.0
        G_b = (Z_c.T * m_q[None, :]) @ Z_c - np.outer(z_sum, d_mu) - np.outer(d_mu, z_sum) + 60.0 * np.outer(d_mu, d_mu)
        s_dense[b] = float(np.hypot(np.sqrt(max(np.linalg.eigvalsh(G_b)[-1], 0.0)), e_sc))
    max_gram_err = float(np.max(np.abs(s_fast - s_dense)))
    assert max_gram_err < 1e-12, f"Sparse-sliced Multinomial-Gram mismatch: {max_gram_err:.2e}"

    # 3. Verify official ScreeNOT integration
    if has_optional_package("screenot"):
        k_sn, rat_sn, tau_sn, k_raw = screenot_k(rng.normal(0.0, 1.0, size=(120, 200)), k_cap=10)
        assert k_sn == 0 and np.isfinite(tau_sn) and rat_sn < 1.05
    print(f"[PASS] Proposition S2 Delta-J={ana_delta:.3f}>0, sparse-sliced Gram err={max_gram_err:.2e} & ScreeNOT verified")


def test_theorem1_kkt_leakage_and_energy_conservation():
    # 1. Canonical 2-gene leakage-truncation paradox
    h_ref = np.array([[1.0, 0.0]], dtype=np.float64)
    h_new = np.array([[0.6, 0.8]], dtype=np.float64)
    x = np.array([[2.6, 0.8]], dtype=np.float64)
    c0 = fit_nnls_batch(x, h_ref)
    delta = c0 - np.array([[2.0]])
    r0 = x - c0 @ h_ref
    assert abs(float(delta[0, 0]) - 0.6) < 1e-12
    assert np.allclose(r0, [[0.0, 0.8]], atol=1e-12)
    assert abs(float(np.sum(r0 ** 2) + np.sum((delta @ h_ref) ** 2) - np.sum(h_new ** 2))) < 1e-12

    # 2. Multi-program interior KKT leakage lower bound & exact energy conservation
    rng = np.random.default_rng(2031)
    k_ref, g, n_cells = 5, 60, 40
    H_r = rng.uniform(0.05, 1.0, size=(k_ref, g))
    H_r /= np.linalg.norm(H_r, axis=1, keepdims=True)
    H_n = rng.uniform(0.05, 1.0, size=(1, g))
    H_n /= np.linalg.norm(H_n, axis=1, keepdims=True)
    C_r_star = rng.uniform(1.5, 3.0, size=(n_cells, k_ref))
    C_n_star = rng.uniform(0.4, 1.2, size=(n_cells, 1))
    X = C_r_star @ H_r + C_n_star @ H_n
    C_r0 = fit_nnls_batch(X, H_r)
    Delta = C_r0 - C_r_star
    R0 = X - C_r0 @ H_r
    G_r = H_r @ H_r.T
    M_rn = H_r @ H_n.T
    kkt_margin = Delta @ G_r - C_n_star @ M_rn.T
    assert float(kkt_margin.min()) >= -1e-10, f"KKT leakage violated: min={kkt_margin.min():.3e}"
    # Exact Pythagorean energy conservation: ||R0_i||^2 + ||Delta_i H_r||^2 == ||c_{n,i}^* H_n||^2
    lhs = np.sum(R0 ** 2, axis=1) + np.sum((Delta @ H_r) ** 2, axis=1)
    rhs = np.sum((C_n_star @ H_n) ** 2, axis=1)
    max_rel = float(np.max(np.abs(lhs - rhs) / np.maximum(rhs, 1e-12)))
    assert max_rel < 1e-11, f"Energy conservation violated: max_rel={max_rel:.3e}"
    # Unconstrained projection lower bound
    Delta_ls = (C_n_star @ M_rn.T) @ np.linalg.inv(G_r)
    assert np.all(np.sum((Delta @ H_r) ** 2, axis=1) + 1e-10 >= np.sum((Delta_ls @ H_r) ** 2, axis=1))
    print(f"[PASS] Theorem 1 KKT leakage bound & exact energy conservation (max_rel={max_rel:.2e})")


def test_theorem2a_prevalence_centering_law():
    n_q, g = 200, 40
    gamma = 2.0
    r_perp = np.zeros(g, dtype=np.float64)
    r_perp[:10] = 1.0 / np.sqrt(10.0)
    for p in (0.25, 0.50, 1.00):
        n_pos = int(round(n_q * p))
        z = np.zeros((n_q, 1), dtype=np.float64)
        z[:n_pos, 0] = gamma
        R_ref_c = z @ r_perp[None, :]
        R_q_c = R_ref_c - R_ref_c.mean(axis=0, keepdims=True)
        s_ref = float(np.linalg.svd(R_ref_c, compute_uv=False)[0])
        s_qry = float(np.linalg.svd(R_q_c, compute_uv=False)[0])
        exp_ref = float(np.sqrt(n_q * p) * gamma)
        exp_qry = float(np.sqrt(n_q * p * (1.0 - p)) * gamma)
        assert abs(s_ref - exp_ref) < 1e-10, f"p={p}: ref-mean s1={s_ref} vs {exp_ref}"
        assert abs(s_qry - exp_qry) < 1e-10, f"p={p}: query-mean s1={s_qry} vs {exp_qry}"
    print("[PASS] Theorem 2A prevalence centering law (sqrt(p) vs sqrt(p(1-p)), collapse at p=1)")


def test_theorem2b_anchor_blocks_negative_transfer_and_recovers_cr():
    rng = np.random.default_rng(2032)
    k_ref, g_anchor, g_shared, n_cells = 4, 24, 36, 30
    H_r = np.zeros((k_ref, g_anchor + g_shared), dtype=np.float64)
    H_r[:, :g_anchor] = rng.uniform(0.1, 1.0, size=(k_ref, g_anchor))
    H_r[:, g_anchor:] = rng.uniform(0.1, 1.0, size=(k_ref, g_shared))
    H_r /= np.linalg.norm(H_r, axis=1, keepdims=True)
    H_n = np.zeros((1, g_anchor + g_shared), dtype=np.float64)
    H_n[0, g_anchor:] = rng.uniform(0.1, 1.0, size=g_shared)
    H_n /= np.linalg.norm(H_n, axis=1, keepdims=True)

    C_r_star = rng.uniform(1.0, 2.5, size=(n_cells, k_ref))
    C_n_star = rng.uniform(0.5, 1.5, size=(n_cells, 1))
    X = C_r_star @ H_r + C_n_star @ H_n

    # 1. Anchor-gene exact recovery of C_r^*
    H_r_A = H_r[:, :g_anchor]
    assert np.linalg.matrix_rank(H_r_A) == k_ref
    C_r_rec = X[:, :g_anchor] @ np.linalg.pinv(H_r_A)
    rec_err = float(np.max(np.abs(C_r_rec - C_r_star)))
    assert rec_err < 1e-11, f"Anchor recovery failed: err={rec_err:.3e}"

    # 2. Negative transfer (h_n - eps * h_r) violates non-negativity on anchor genes for every eps > 0
    for eps in (1e-4, 0.05, 0.2):
        assert float((H_n[0] - eps * H_r[0]).min()) < 0.0
    print(f"[PASS] Theorem 2B anchor recovery (err={rec_err:.2e}) & negative-transfer blocking verified")


def test_theorem3_exact_anchor_overlap_leakage_law():
    rho = 0.35
    n_cells = 40
    R_zero = np.zeros((20, 3), dtype=np.float64)
    for s in (0.25, 0.50, 1.00):
        a = np.sqrt(1.0 - s)
        b = np.sqrt(s)
        u = rho / b
        v = np.sqrt(max(1.0 - u * u, 0.0))
        H_r = np.array([[a, b, 0.0]], dtype=np.float64)
        H_n = np.array([[0.0, u, v]], dtype=np.float64)
        C_r_true = np.full((n_cells, 1), 2.5, dtype=np.float64)
        C_n_true = np.full((n_cells, 1), 1.0, dtype=np.float64)
        X = C_r_true @ H_r + C_n_true @ H_n
        for beta in (0.5, 1.0, 2.0):
            res = fit_calgep(
                X, H_r, R_ref=R_zero, k_max=1, n_draws=20,
                ortho_beta=beta, n_iter=300, tol=1e-13, seed=0,
            )
            assert res["k_new"] == 1
            obs_ratio = float(np.mean(res["C_ref"] - C_r_true)) / rho
            pred_ratio = (beta * s) / ((1.0 - s) + beta * s)
            err = abs(obs_ratio - pred_ratio)
            assert err < 1e-3, (
                f"Theorem 3 mismatch at s={s}, beta={beta}: obs={obs_ratio:.5f}, pred={pred_ratio:.5f}"
            )
    print("[PASS] Theorem 3 exact anchor-overlap leakage law delta*(beta)/rho = beta*s / ((1-s)+beta*s) (<1e-3)")


def test_bbp_energy_conservation_and_radon_nikodym_weights():
    from calgep.core import _compute_usage_match_weights

    rng = np.random.default_rng(2029)
    n_ref, g, k_r = 400, 600, 6
    H_r = rng.uniform(0.05, 0.5, size=(k_r, g))
    H_r /= np.linalg.norm(H_r, axis=1, keepdims=True)
    C_r = rng.uniform(0.5, 2.0, size=(n_ref, k_r))
    X_r = np.maximum(C_r @ H_r + rng.normal(0.0, 0.4, size=(n_ref, g)), 0.0)
    sk = build_reference_sketch(X_r, H_r, C_ref=C_r, rank=32, seed=0)

    # Exact per-cell energy conservation: ||Z_boot||^2 + cell_perp_boot == ||Z_global||^2 + cell_perp_sq
    e_raw = np.sum(sk["Z_global"] ** 2, axis=1) + sk["cell_perp_sq"]
    e_boot = np.sum(sk["Z_boot"] ** 2, axis=1) + sk["cell_perp_boot"]
    max_rel = float(np.max(np.abs(e_boot - e_raw) / np.maximum(e_raw, 1e-12)))
    assert max_rel < 1e-12, f"BBP sketch violated energy conservation: {max_rel:.2e}"
    assert np.all(sk["bbp_shrink"] > 0.0) and np.all(sk["bbp_shrink"] <= 1.0 + 1e-12)

    # Radon-Nikodym-inspired self-inclusive k-NN weights: exact self-copy Q=R yields w_i = 1/n_ref identically
    w_self = _compute_usage_match_weights(C_r, C_r, n_neighbors=15, append_l1=True)
    max_dev = float(np.max(np.abs(w_self - 1.0 / n_ref)))
    assert max_dev < 1e-12, f"Self-inclusive k-NN weights not uniform on self-copy Q=R: max_dev={max_dev:.2e}"
    # 3-point isolated outlier boundary {0, 1, 10} with k=1: self-inclusive d_{r->r} >= 1 preserves w = (1/3, 1/3, 1/3)
    R3 = np.array([[0.0], [1.0], [10.0]])
    w3 = _compute_usage_match_weights(R3, R3, n_neighbors=1, append_l1=False)
    assert float(np.max(np.abs(w3 - 1.0 / 3.0))) < 1e-12, f"3-point self-copy check failed: {w3}"
    print(f"[PASS] BBP sketch energy conservation (err={max_rel:.2e}) & self-inclusive k-NN Q=R identity ({max_dev:.2e})")


def test_theorem3_multireference_beta_eff_law():
    from scipy.optimize import minimize
    from calgep.core import _spectral_norm_ref

    # Verify Rayleigh curvature bound sigma_min(H_bar)^2 <= kappa <= 1 AND the 4-gene K_r=2 counterexample
    # showing exact 1D reduction holds strictly for K_r=1 while multi-ref beta_eff is an empirical approximation.
    Hr2 = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]], dtype=np.float64) / np.sqrt(2.0)
    hn_star = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64) / np.sqrt(2.0)
    H_bar = _spectral_norm_ref(Hr2)
    kappa = float(np.sum((H_bar @ Hr2[0]) ** 2))
    s_min_sq = float(np.linalg.eigvalsh(H_bar @ H_bar.T)[0])
    assert s_min_sq - 1e-12 <= kappa <= 1.0 + 1e-12
    assert abs(kappa - 5.0 / 6.0) < 1e-12

    cr_star = np.array([[10.0, 10.0]])
    X = cr_star @ Hr2 + hn_star[None, :]
    delta_nnls = fit_nnls_batch(X, Hr2)[0] - cr_star[0]
    def _obj(z):
        res = X[0] - z[:2] @ Hr2 - z[2:]
        return 0.5 * float(np.dot(res, res)) + 0.5 * float(np.dot(H_bar @ z[2:], H_bar @ z[2:]))
    sol = minimize(_obj, np.concatenate([cr_star[0], hn_star]), bounds=[(0.0, None)] * 6, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-13})
    ratio_true = float((sol.x[0] - cr_star[0, 0]) / delta_nnls[0])
    ratio_1d = (kappa * 0.5) / (0.5 + kappa * 0.5)
    assert abs(ratio_true - 5.0 / 6.0) < 1e-5 and abs(ratio_1d - 5.0 / 11.0) < 1e-12
    assert abs(ratio_true - ratio_1d) > 0.35, "Expected strict separation between coupled K_r=2 opt and 1D approx"
    print(f"[PASS] Theorem 3 boundary verified: kappa={kappa:.4f} in [{s_min_sq:.4f}, 1.0]; K_r=2 coupled opt={ratio_true:.4f} (5/6) != 1D approx={ratio_1d:.4f} (5/11)")


def test_m1_mixing_invariance_counterexample():
    """Exact 3-gene counterexample proving sum(U) flips cell ranking under B>=0 mixing while ||(UW)_i||_2 is strictly invariant."""
    H = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    W_star = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    U_star = np.array([[1.0, 1.0], [0.0, 1.6], [0.0, 0.0]], dtype=np.float64)
    C_star = np.ones((3, 1), dtype=np.float64)

    W_prime = np.array([[0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    U_prime = np.array([[np.sqrt(2.0), 0.0], [0.0, 1.6], [0.0, 0.0]], dtype=np.float64)

    # Both factorizations are exact, unit-row-norm, non-negative, and zero-overlap (zero objective)
    assert np.allclose(U_star @ W_star, U_prime @ W_prime, atol=1e-14)
    assert np.allclose(np.linalg.norm(W_star, axis=1), 1.0, atol=1e-14)
    assert np.allclose(np.linalg.norm(W_prime, axis=1), 1.0, atol=1e-14)
    assert np.allclose(H @ W_star.T, 0.0, atol=1e-14) and np.allclose(H @ W_prime.T, 0.0, atol=1e-14)

    # sum(U) reverses cell 0 vs cell 1 ranking (2.0 > 1.6 becomes sqrt(2) < 1.6)
    s_star, s_prime = U_star.sum(axis=1), U_prime.sum(axis=1)
    assert s_star[0] > s_star[1] and s_prime[0] < s_prime[1]

    # Mixing-invariant a_i = ||(UW)_i||_2 is strictly identical to machine precision
    a_star = compute_novelty_score(U_star, W_star)
    a_prime = compute_novelty_score(U_prime, W_prime)
    assert np.allclose(a_star, a_prime, atol=1e-14)
    assert np.allclose(a_star, np.linalg.norm(U_star @ W_star, axis=1), atol=1e-14)

    # Relative novelty norm matches direct matrix evaluation and L=1 reduces to U[:,0]
    X = C_star @ H + U_star @ W_star
    rel_a = compute_relative_novelty_score(sparse.csr_matrix(X), U_prime, W_prime)
    assert np.allclose(rel_a, a_star / np.linalg.norm(X, axis=1), atol=1e-14)
    a_l1 = compute_novelty_score(U_star[:, :1], W_star[:1, :])
    assert np.allclose(a_l1, U_star[:, 0], atol=1e-14)
    print(f"[PASS] M1 3-gene counterexample: sum(U) flips rank while ||(UW)_i||_2 invariant (err={np.max(np.abs(a_star-a_prime)):.1e})")


def test_m3_qr_nnls_zero_jitter_and_rank_deficient():
    """Verify thin-QR / SVD NNLS solves unperturbed KKT exactly with zero ridge jitter on ill-conditioned and singular H."""
    rng = np.random.default_rng(2035)
    # 1. Ill-conditioned full-rank H (kappa ~ 1e5): QR preserves kappa(H) instead of kappa(H)^2 and adds zero ridge
    g, k, n = 120, 6, 30
    H_ill = rng.uniform(0.05, 1.0, size=(k, g))
    H_ill[-1] = H_ill[0] + 1e-5 * rng.uniform(0.0, 1.0, size=g)
    X = rng.uniform(0.0, 2.0, size=(n, g))
    C_qr = fit_nnls_batch(X, H_ill)
    for i in range(n):
        r_i = X[i] - C_qr[i] @ H_ill
        grad = -(H_ill @ r_i)
        assert float(grad.min()) >= -1e-8, f"QR NNLS dual KKT violated: {grad.min():.2e}"
        comp = float(np.max(np.abs(C_qr[i] * grad)))
        assert comp < 1e-7, f"QR NNLS complementarity violated: {comp:.2e}"

    # 2. Strictly rank-deficient H (duplicate row): SVD fallback achieves exact unperturbed objective (no ridge bias)
    H_dup = np.vstack([H_ill[:4], H_ill[0:1]])
    C_svd = fit_nnls_batch(X, H_dup)
    C_full_ref = np.array([nnls(H_dup.T, X[i])[0] for i in range(n)])
    obj_svd = np.sum((X - C_svd @ H_dup) ** 2, axis=1)
    obj_ref = np.sum((X - C_full_ref @ H_dup) ** 2, axis=1)
    max_obj_diff = float(np.max(np.abs(obj_svd - obj_ref)))
    assert max_obj_diff < 1e-10, f"Rank-deficient SVD NNLS objective differed from exact nnls: {max_obj_diff:.2e}"
    print(f"[PASS] m3 QR/SVD NNLS exact zero-jitter KKT (ill-cond & singular obj_diff={max_obj_diff:.2e})")


def test_m4_anova_donor_debiasing_unbiased_pretruncation():
    """Monte Carlo verification that corrected finite-donor ANOVA pre-truncation estimator is unbiased for tau^2."""
    from calgep.core import _anova_donor_shrinkage_factors

    rng = np.random.default_rng(2036)
    g = 20
    tau2_true = 2.0
    sigma2_true = 10.0
    # Unbalanced donor cell counts: n_d in [10, 15, 25, 60] (small n amplifies old -sigma^2/(n(D-1)) bias!)
    d_counts = np.array([10, 15, 25, 60], dtype=np.float64)
    n_don = len(d_counts)
    n_mc = 4000
    est_vals = []
    for _ in range(n_mc):
        a_d = rng.normal(0.0, np.sqrt(tau2_true / g), size=(n_don, g))
        means = np.zeros((n_don, g))
        win_ss = 0.0
        for idx, nd in enumerate(d_counts.astype(int)):
            eps = rng.normal(0.0, np.sqrt(sigma2_true / g), size=(nd, g))
            x_d = a_d[idx][None, :] + eps
            mu_d = x_d.mean(axis=0)
            means[idx] = mu_d
            win_ss += float(np.sum((x_d - mu_d[None, :]) ** 2))
        mcs_hat = win_ss / float(np.sum(d_counts) - n_don)
        offsets = means - means.mean(axis=0, keepdims=True)
        full_sq = np.sum(offsets * offsets, axis=1)
        _, pre_trunc = _anova_donor_shrinkage_factors(full_sq, d_counts, d_counts, mcs_hat, 0.0)
        est_vals.append(float(pre_trunc.mean()))
    mc_mean = float(np.mean(est_vals))
    mc_se = float(np.std(est_vals, ddof=1) / np.sqrt(n_mc))
    assert abs(mc_mean - tau2_true) < 3.5 * mc_se, f"Unbalanced ANOVA pre-truncation biased: {mc_mean:.4f} vs {tau2_true:.4f} (SE={mc_se:.4f})"
    print(f"[PASS] m4 exact finite-donor weighted ANOVA pre-truncation unbiased (est={mc_mean:.4f} vs true={tau2_true:.4f}, SE={mc_se:.4f})")


def test_m2a_sketch_vs_exact_mean_interface():
    """Verify exact_ref_mean=True returns exact R_Y^T pi while compact sketch returns rank-r projected mean."""
    rng = np.random.default_rng(2037)
    n_ref, n_q, g, k_ref = 160, 80, 120, 4
    H_ref = rng.uniform(0.05, 0.8, size=(k_ref, g))
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    C_ref = rng.uniform(0.2, 2.0, size=(n_ref, k_ref))
    X_ref = np.maximum(C_ref @ H_ref + rng.normal(0.0, 0.25, size=(n_ref, g)), 0.0)
    C_ref0 = fit_nnls_batch(X_ref, H_ref)
    R_ref = X_ref - C_ref0 @ H_ref
    sk = build_reference_sketch(R_ref=R_ref, C_ref=C_ref0, rank=8, seed=0)

    # Uniform weights: rank-r sketch mean == exact R_ref mean == mu_global identically
    w_unif = np.full(n_ref, 1.0 / n_ref)
    assert np.allclose(sketch_mean_vector(sk, w_unif), w_unif @ R_ref, atol=1e-12)

    # Non-uniform weights via query shift: exact_ref_mean=True gives exact R_Y^T pi while default gives rank-r sketch
    X_q = np.maximum(rng.uniform(0.2, 2.0, size=(n_q, k_ref)) @ H_ref + rng.normal(0.0, 0.25, size=(n_q, g)), 0.0)
    res_sk = fit_calgep(X_q, H_ref, ref_sketch=sk, n_draws=40, seed=0)
    res_ex = fit_calgep(X_q, H_ref, ref_sketch=sk, R_ref=R_ref, exact_ref_mean=True, n_draws=40, seed=0)
    assert res_sk["mu_source"] == "sketch_rank_r" and res_ex["mu_source"] == "exact_R_ref"
    assert res_sk["novelty_score"].shape == (n_q,) and res_ex["novelty_score"].shape == (n_q,)
    assert float(np.linalg.norm(res_ex["mu_ref"] - res_sk["mu_ref"])) > 1e-6
    print("[PASS] M2A compact rank-r sketch mean vs exact_ref_mean=True interface contract verified")


def test_m5_true_signed_r_orientation():
    """Verify aggregate bar{u}^T W_pm automatically carries positive signed correlation (without abs) on both gain and LOF."""
    rng = np.random.default_rng(2038)
    n_ref, n_q, g, k_ref = 300, 240, 160, 4
    H_ref = rng.uniform(0.05, 0.3, size=(k_ref, g))
    H_ref[0, :30] += 1.4
    H_ref /= np.linalg.norm(H_ref, axis=1, keepdims=True)
    X_ref = np.maximum(rng.uniform(1.5, 4.0, size=(n_ref, k_ref)) @ H_ref + rng.normal(0.0, 0.08, size=(n_ref, g)), 0.0)
    sk = build_reference_sketch(X_ref, H_ref, seed=0)

    # Case 1: Gain-of-function positive shift
    X_q_gain = np.maximum(rng.uniform(1.5, 4.0, size=(n_q, k_ref)) @ H_ref + rng.normal(0.0, 0.08, size=(n_q, g)), 0.0)
    X_q_gain[:120, 40:70] += 1.5
    gt_gain = X_q_gain[:120].mean(axis=0) - X_q_gain[120:].mean(axis=0)
    res_g = fit_calgep(X_q_gain, H_ref, ref_sketch=sk, k_max=3, n_draws=60, seed=0)
    r_gain = float(np.corrcoef(res_g["C_new"].mean(axis=0) @ res_g["H_signed"], gt_gain)[0, 1])
    assert r_gain > 0.90, f"Expected positive true signed r on gain shift, got {r_gain:.3f}"

    # Case 2: Loss-of-function repression shift
    X_q_lof = rng.uniform(1.5, 4.0, size=(n_q, k_ref)) @ H_ref
    X_q_lof[:120, :30] *= 0.15
    X_q_lof[:120, 30:45] += 0.8
    X_q_lof = np.maximum(X_q_lof + rng.normal(0.0, 0.08, size=(n_q, g)), 0.0)
    gt_lof = X_q_lof[:120].mean(axis=0) - X_q_lof[120:].mean(axis=0)
    res_l = fit_calgep(X_q_lof, H_ref, ref_sketch=sk, k_max=3, n_draws=60, seed=0)
    r_lof = float(np.corrcoef(res_l["C_new"].mean(axis=0) @ res_l["H_signed"], gt_lof)[0, 1])
    assert r_lof > 0.85, f"Expected positive true signed r on LOF shift without abs(), got {r_lof:.3f}"
    print(f"[PASS] m5 true signed Pearson r > 0 without abs() on gain ({r_gain:.3f}) and LOF ({r_lof:.3f})")


def test_v2_first_principles_upgrades():
    # 1. Exact SVD condition check on ill-conditioned Kahan-like upper-triangular structure (diag all 1, tiny sigma_min)
    rng = np.random.default_rng(2029)
    k = 12
    c_k, s_k = 0.28, np.sqrt(1.0 - 0.28 * 0.28)
    K_mat = np.eye(k)
    for i in range(k):
        K_mat[i, i:] *= s_k ** i
        for j in range(i + 1, k):
            K_mat[i, j] = -c_k * (s_k ** i)
    H_ill = np.abs(K_mat @ rng.uniform(0.0, 1.0, size=(k, 60)))
    H_ill[-1] = H_ill[:-1].mean(axis=0) + 1e-13 * rng.uniform(0.0, 1.0, size=60)
    X_ill = rng.uniform(0.0, 1.0, size=(15, 60))
    C_ill = fit_nnls_batch(X_ill, H_ill)
    assert np.all(np.isfinite(C_ill)) and np.all(C_ill >= 0.0)

    # 2. Ionides sqrt(N_0) density-ratio truncation: exact Q=R identity + bounds outlier weight explosion + cached k-NN match
    from calgep.sketch import _compute_usage_match_weights, _fit_knn_match_cache
    F_ref = rng.normal(0.0, 1.0, size=(400, 6))
    F_ref[0] = np.full(6, 8.0)  # isolated boundary outlier (in_deg == 1)
    cache = _fit_knn_match_cache(F_ref, n_neighbors=15, append_l1=False)
    w_self = _compute_usage_match_weights(F_ref, F_ref, n_neighbors=15, append_l1=False, knn_cache=cache)
    assert np.max(np.abs(w_self - 1.0 / 400.0)) < 1e-12, f"Q=R self-copy violated: {np.max(np.abs(w_self - 1/400))}"
    F_ood = np.full((300, 6), 10.0) + rng.normal(0.0, 0.05, size=(300, 6))
    w_cached = _compute_usage_match_weights(F_ood, F_ref, n_neighbors=15, append_l1=False, knn_cache=cache)
    w_fresh = _compute_usage_match_weights(F_ood, F_ref, n_neighbors=15, append_l1=False, knn_cache=None)
    assert np.allclose(w_cached, w_fresh, atol=1e-12), "Cached k-NN weights diverge from fresh computation"
    assert float(w_cached[0]) <= 0.15, f"Outlier boundary weight exploded without Ionides truncation: {w_cached[0]:.4f}"

    # 3. Within-donor orthogonal energy removes donor-offset double-counting (dense vs sparse CSR exact match)
    n_d, per_d, g = 4, 60, 80
    H_d = rng.uniform(0.1, 1.0, size=(4, g))
    H_d /= np.linalg.norm(H_d, axis=1, keepdims=True)
    C_d = rng.uniform(0.2, 1.5, size=(n_d * per_d, 4))
    don = np.repeat(np.arange(n_d), per_d)
    R_noise = rng.normal(0.0, 0.05, size=(n_d * per_d, g))
    for d_i in range(n_d):
        R_noise[don == d_i] += rng.normal(0.0, 0.5, size=(1, g))
    X_d = np.maximum(C_d @ H_d + R_noise, 0.0)
    sk_dense = build_reference_sketch(X_d, H_d, ref_donors=don, rank=8, seed=0)
    sk_csr = build_reference_sketch(sparse.csr_matrix(X_d), H_d, ref_donors=don, rank=8, seed=0)
    assert "cell_perp_within_donor" in sk_dense and "knn_cache" in sk_dense
    assert np.allclose(sk_dense["cell_perp_within_donor"], sk_csr["cell_perp_within_donor"], atol=1e-8)
    assert float(sk_dense["cell_perp_within_donor"].mean()) < float(sk_dense["cell_perp_boot"].mean()), (
        "Within-donor orthogonal energy should be strictly smaller than uncentered donor-inclusive energy"
    )

    # 4. Default k_max no longer silently capped by k_ref; timings inline breakdown sums to total_sec
    res_t = fit_calgep(X_d[:60], H_d, ref_sketch=sk_dense, seed=0)
    assert len(res_t["singular_values"]) == 20, f"Expected default k_max=20 (not capped by k_ref=4), got {len(res_t['singular_values'])}"
    tm = res_t["timings"]
    sum_stages = tm["stage1_nnls_sec"] + tm["stage2_knn_sec"] + tm["stage2_gate_rsvd_sec"] + tm["stage3_hals_sec"]
    assert abs(sum_stages - tm["total_sec"]) <= 0.05 * max(tm["total_sec"], 0.05) + 0.01

    # 5. Non-unit-L2 H_ref warning contract in both build_reference_sketch and fit_calgep
    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        sk_un = build_reference_sketch(X_d, 2.5 * H_d, rank=8, seed=0)
        fit_calgep(X_d[:60], 2.5 * H_d, ref_sketch=sk_un, seed=0)
        assert any("unit-L2" in str(w.message) for w in w_rec), "Expected unit-L2 row-norm UserWarning for scaled H_ref"
    print("[PASS] First-principles upgrades: exact SVD-R check, Ionides sqrt(N0) + kNN cache, within-donor perp, k_max=20, timings & H_ref norm guard")


def test_cone_boundary_counterexample_distinct_from_theorem1_4():
    """Verify exact 2-row cone-boundary counterexample (Main §2.3 & Note S1): P^perp x = 0 yet noiseless r_0 != 0."""
    H = np.array([[1.0, 0.0], [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)]], dtype=np.float64)
    x0 = np.array([[0.0, 1.0]], dtype=np.float64)
    P = H.T @ np.linalg.inv(H @ H.T) @ H
    assert np.allclose(P, np.eye(2), atol=1e-12), "Expected full-space projector P = I"
    r_unconstrained = x0[0] - P @ x0[0]
    assert np.linalg.norm(r_unconstrained) < 1e-14

    c0 = fit_nnls_batch(x0, H)[0]
    r0 = x0[0] - c0 @ H
    assert np.allclose(c0, [0.0, 1.0 / np.sqrt(2.0)], atol=1e-12)
    assert np.allclose(r0, [-0.5, 0.5], atol=1e-12), f"Expected cone-boundary residual (-0.5, 0.5), got {r0}"
    # Noiseless cone-boundary residual norm is 1/sqrt(2) > 0 even at E = 0, distinct from Theorem 1(4) noise stability:
    e = np.array([[0.04, -0.05]], dtype=np.float64)
    c_noisy = fit_nnls_batch(x0 + e, H)[0]
    smin_H = float(np.linalg.svd(H, compute_uv=False)[-1])
    assert float(np.linalg.norm(c_noisy - c0)) <= float(np.linalg.norm(P @ e[0])) / smin_H + 1e-12
    print("[PASS] 2-row cone-boundary counterexample (P^perp x = 0, noiseless r_0 = (-1/2, 1/2)) distinct from Theorem 1(4)")


def test_stage2_vs_stage3_orthogonal_background_mechanism():
    """Verify 3-gene orthogonal background mechanism: h=(1,0,0), x=(c, b, a).

    Stage 2 subtracts persistent orthogonal background b via R = X - C_0 H - 1 mu^T so null (a=0) stays silent;
    when a > 0 triggers Stage 3 on uncentered X, non-negative W absorbs b whereas C stays exact and Stage-1 centered W_pm cancels b.
    """
    rng = np.random.default_rng(123)
    n_ref, n_q = 60, 60
    H = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    c_ref = rng.uniform(2.0, 4.0, size=(n_ref, 1))
    b_val = 1.5
    e_ref = rng.normal(0.0, 0.02, size=(n_ref, 3))
    X_ref = np.maximum(c_ref @ H + np.array([[0.0, b_val, 0.0]]) + e_ref, 0.0)
    sk = build_reference_sketch(X_ref, H, seed=0)

    # 1. Null query with same persistent orthogonal background b (a = 0): Stage 2 stays silent
    c_q = rng.uniform(2.0, 4.0, size=(n_q, 1))
    X_null = np.maximum(c_q @ H + np.array([[0.0, b_val, 0.0]]) + rng.normal(0.0, 0.02, size=(n_q, 3)), 0.0)
    res_null = fit_calgep(X_null, H, ref_sketch=sk, seed=0)
    assert res_null["k_new"] == 0, f"Expected k_new=0 under matched orthogonal background, got {res_null['k_new']}"

    # 2. Pure 100% novel query (a = 2.0 on gene 3) coexisting with persistent orthogonal background b = 1.5 on gene 2
    X_pert = c_q @ H + np.array([[0.0, b_val, 2.0]])
    res_p = fit_calgep(X_pert, H, ref_sketch=sk, ortho_beta=1.0, seed=0)
    assert res_p["k_new"] == 1
    # Stage-3 reference coordinate C remains exact (unaffected by orthogonal b)
    assert np.allclose(res_p["C_ref"], c_q, atol=1e-6), "Orthogonal background distorted C_ref"
    # Stage-3 uncentered W absorbs both b and a on genes (2, 3), with W_0 = 0
    w_est = res_p["H_new"][0]
    w_expected = np.array([0.0, b_val, 2.0]) / np.hypot(b_val, 2.0)
    assert float(np.dot(w_est, w_expected)) > 0.999, f"Expected Stage-3 W aligned to (0,b,a), got {w_est}"
    # Post-hoc signed readout W_pm regressed on Stage-1 centered R cancels b and isolates gene 3 (0, 0, a)
    w_pm = res_p["H_signed"][0]
    assert abs(w_pm[1]) < 0.05 * abs(w_pm[2]), f"Expected W_pm to cancel background b, got {w_pm}"
    assert w_pm[2] > 0.5, f"Expected strong positive novel gene 3 in W_pm, got {w_pm}"
    print("[PASS] 3-gene Stage-2/3 orthogonal background mechanism: null k=0, exact C, W absorbs (0,b,a), W_pm cancels b")


def test_fixed_h_mcr_als_and_ref_q_gate():
    """Verify Fixed-H MCR-ALS solver invariants and matched-protocol Reference Q-residual gate (Multinomial + Donor-Block)."""
    d = generate_openset_dataset(n_ref=320, n_query=220, n_genes=300, k_ref=5, k_new=1, overlap_frac=0.4, seed=31)
    H_ref = d["H_ref_log"]
    H_ref = H_ref / np.maximum(np.linalg.norm(H_ref, axis=1, keepdims=True), 1e-12)
    X_q = d["X_query"]
    C0 = fit_nnls_batch(X_q, H_ref)
    obj_nnls = 0.5 * float(np.sum((X_q - C0 @ H_ref) ** 2))

    # 1. Fixed-H MCR-ALS: non-negative factors, unit-L2 W rows, monotonic objective descent below NNLS
    mcr = fit_fixed_h_mcr_als(X_q, H_ref, k_new=1, n_iter=20, tol=0.0, seed=31, record_trace=True)
    assert np.all(mcr["C_ref"] >= 0.0) and np.all(mcr["C_new"] >= 0.0) and np.all(mcr["H_raw"] >= 0.0)
    assert np.allclose(np.linalg.norm(mcr["H_raw"], axis=1), 1.0, atol=1e-10)
    trace = np.asarray(mcr["obj_trace"], dtype=np.float64)
    assert len(trace) >= 5 and float(np.diff(trace).max()) <= 1e-9, f"MCR-ALS trace increased: {np.diff(trace).max():.2e}"
    assert trace[-1] < 0.95 * obj_nnls, f"Expected MCR-ALS obj {trace[-1]:.2f} < 0.95 * NNLS {obj_nnls:.2f}"
    r_mcr = float(np.corrcoef(mcr["C_new"][:, 0], d["C_new_true"][:, 0])[0, 1])
    assert r_mcr > 0.90, f"Low MCR-ALS novel usage correlation: {r_mcr:.3f}"

    # 2. Reference Q-residual gate: Multinomial null silent, strong shift triggers
    d_null = generate_openset_dataset(n_ref=400, n_query=240, n_genes=300, k_ref=5, k_new=0, seed=32)
    H_n = d_null["H_ref_log"]
    H_n = H_n / np.maximum(np.linalg.norm(H_n, axis=1, keepdims=True), 1e-12)
    sk_m = build_reference_sketch(d_null["X_ref"], H_n, seed=32)
    C0_n = fit_nnls_batch(d_null["X_query"], H_n)
    mu_n = sketch_mean_vector(sk_m)
    R_n = d_null["X_query"] - C0_n @ H_n - mu_n[None, :]
    q_null = reference_q_residual_gate(R_n, sk_m, n_draws=120, alpha=0.01, seed=32)
    assert q_null["triggered"] == 0, f"Reference Q-gate falsely triggered on Multinomial null: {q_null}"

    R_shift = R_n.copy()
    R_shift[:, :30] += 1.5
    q_pos = reference_q_residual_gate(R_shift, sk_m, n_draws=120, alpha=0.01, seed=32)
    assert q_pos["triggered"] == 1 and q_pos["q_obs"] > q_pos["tau_q"]

    # 3. Reference Q-residual gate: Donor-Block null silent, strong shift triggers
    rng = np.random.default_rng(33)
    n_d, per_d, g = 5, 70, 120
    H_d = rng.uniform(0.05, 0.8, size=(4, g))
    H_d /= np.linalg.norm(H_d, axis=1, keepdims=True)
    don = np.repeat(np.arange(n_d), per_d)
    R_d_noise = rng.normal(0.0, 0.08, size=(n_d * per_d, g))
    for di in range(n_d):
        R_d_noise[don == di] += rng.normal(0.0, 0.22, size=(1, g))
    X_d_ref = np.maximum(rng.uniform(0.2, 1.5, size=(n_d * per_d, 4)) @ H_d + R_d_noise, 0.0)
    sk_db = build_reference_sketch(X_d_ref, H_d, ref_donors=don, seed=33)
    X_d_q = np.maximum(
        rng.uniform(0.2, 1.5, size=(per_d, 4)) @ H_d
        + rng.normal(0.0, 0.08, size=(per_d, g))
        + rng.normal(0.0, 0.20, size=(1, g)),
        0.0,
    )
    R_d_q = X_d_q - fit_nnls_batch(X_d_q, H_d) @ H_d - sketch_mean_vector(sk_db)[None, :]
    q_db_null = reference_q_residual_gate(R_d_q, sk_db, n_draws=120, alpha=0.01, seed=33)
    assert q_db_null["triggered"] == 0, f"Donor-Block Q-gate falsely triggered on null donor: {q_db_null}"
    R_d_pos = R_d_q.copy()
    R_d_pos[:, :35] += 1.8
    q_db_pos = reference_q_residual_gate(R_d_pos, sk_db, n_draws=120, alpha=0.01, seed=33)
    assert q_db_pos["triggered"] == 1
    print(f"[PASS] Fixed-H MCR-ALS monotonic descent (obj {obj_nnls:.1f}->{trace[-1]:.1f}) & Reference Q-gate (Multinomial + Donor-Block) verified")


def test_deliverables_and_structure():
    required = []
    for stem in EXPECTED_FIGURES:
        required.append(f"figures/{stem}.pdf")
    required.extend(EXPECTED_BENCHMARKS)
    required.extend([
        "results/theory/theory_prop1_leakage_paradox.csv",
        "results/theory/theory_prop2a_centering_rank1.csv",
        "results/theory/theory_prop2b_3_anchor_phase.csv",
        "results/theory/theory_real_anchor_energy.csv",
        "results/calibration/null_calibration_rmt.csv",
        "results/calibration/null_covariate_stress.csv",
        "results/calibration/calibration_fpr_alpha_curve.csv",
        "results/calibration/sketch_vs_fullgene_audit.csv",
        "results/calibration/donor_lodo_null_and_rare.csv",
        "results/calibration/multiprog_rank_confusion.csv",
        "results/calibration/calibration_nq_scaling.csv",
        "results/calibration/kref_robustness.csv",
        "results/calibration/draw_convergence.csv",
        "results/calibration/init_stability.csv",
        "results/calibration/ortho_beta_sensitivity.csv",
        "results/calibration/ortho_beta_multicohort_sensitivity.csv",
        "results/calibration/knn_sensitivity.csv",
        "results/calibration/donor_count_power.csv",
        "results/calibration/matching_leakage_stress.csv",
        "results/theory/prevalence_bbp_frontier.csv",
        "results/theory/real_leakage_healing.csv",
        "results/theory/real_leakage_summary.csv",
        "results/theory/real_leakage_donor_stats.csv",
        "results/theory/spikein_ground_truth_recovery.csv",
        "results/theory/factorial_2x2_leakage_vs_stateshift.csv",
        "results/theory/stage3_background_coexistence.csv",
        "results/theory/overlap_boundary_sweep.csv",
        "results/benchmarks/harmony_distortion_contrast.csv",
        "results/benchmarks/ablations_five_mechanisms.csv",
        "results/benchmarks/paired_hals_ablation_stats.csv",
        "results/benchmarks/cpu_sparse_scaling.csv",
        "results/benchmarks/track1_runtime_summary.csv",
        "results/calibration/dictionary_robustness.csv",
        "results/biology/biology_enrichment.csv",
        "results/biology/biology_enrichment_hallmark.csv",
        "results/biology/biology_enrichment_hallmark_rank.csv",
        "results/biology/biology_enrichment_topn_sensitivity.csv",
        "results/biology/biology_lineage_stats.csv",
        "results/biology/biology_top_genes.csv",
        "results/umap/biology_umap_coords.csv",
        "results/biology/papalexi_independent_de_validation.csv",
        "results/biology/papalexi_25guide_ranking.csv",
        "results/calibration/papalexi_loro_null.csv",
        "results/theory/chemometrics_spectra_profiles.csv",
        "results/theory/chemometrics_spectra_gate.csv",
        "results/theory/chemometrics_spectra_gate_val.csv",
        "results/theory/chemometrics_spectra_recovery.csv",
        "results/theory/chemometrics_spectra_beta.csv",
        "results/theory/chemometrics_spectra_rank.csv",
        "results/theory/chemometrics_spectra_band.csv",
        "results/theory/chemometrics_spectra_init_summary.csv",
        "results/theory/chemometrics_spectra_blind_opa.csv",
        "results/theory/chemometrics_spectra_resolved.csv",
        "results/theory/monocyte_precision_recall_audit.csv",
        "results/theory/kang_stim_confusion_5seed.csv",
        "results/calibration/ref_q_gate_comparison.csv",
        "results/calibration/fullgene_q_vs_sigma1_audit.csv",
        "results/calibration/fullgene_q_vs_sigma1_nb1000.csv",
        "results/calibration/synthetic_stress_saturation.csv",
        "results/calibration/synthetic_stress_sparsity.csv",
        "results/calibration/synthetic_stress_collinear_batch.csv",
        "results/calibration/disjoint_dict_cal_audit.csv",
        "results/calibration/neff_covariate_audit.csv",
        "results/calibration/qc_doublet_ambient_stress.csv",
        "results/biology/wpm_subspace_audit.csv",
        "results/SUMMARY_TABLES.md",
        "results/umap/umap_multimethod_kang.csv",
        "results/umap/umap_multimethod_metrics.csv",
        "results/umap/umap_multicohort_baron_acinar.csv",
        "results/umap/umap_multicohort_papalexi_ko.csv",
        "results/biology/biology_signed_r_diagnosis.csv",
        "results/biology/biology_signed_repression_probe.csv",
        "results/benchmarks/benchmark_track1_gep.csv",
        "results/benchmarks/benchmark_track2_plugin_gate.csv",
        "results/benchmarks/benchmark_track3_symphony_gate.csv",
        "results/benchmarks/benchmark_track3_neural_embed.csv",
        "results/benchmarks/benchmark_official_packages.csv",
        "results/consistency_manifest.json",
        "manuscript/elsevier_chemolab/metrics_macros.tex",
        "manuscript/elsevier_chemolab/references.bib",
        "manuscript/elsevier_chemolab/main.tex",
        "manuscript/elsevier_chemolab/supplementary.tex",
        "manuscript/elsevier_chemolab/highlights.txt",
        "manuscript/elsevier_chemolab/figures/Fig1.pdf",
        "manuscript/elsevier_chemolab/figures/FigS1.pdf",
        "manuscript/elsevier_chemolab/figures/FigS2.pdf",
        "manuscript/elsevier_cbc/metrics_macros.tex",
        "manuscript/elsevier_cbc/references.bib",
        "manuscript/elsevier_cbc/main.tex",
        "manuscript/elsevier_cbc/supplementary.tex",
        "manuscript/elsevier_cbc/highlights.txt",
        "manuscript/elsevier_cbc/figures/Fig1.pdf",
        "manuscript/elsevier_cbc/figures/FigS1.pdf",
        "manuscript/elsevier_cbc/figures/FigS2.pdf",
        "README.md",
        "pyproject.toml",
        "reproduce.py",
        "tests/quickstart_anndata.py",
        "figures/build_all_figures.py",
    ])
    missing = [p for p in required if not ((REPO_ROOT / p).exists() and (REPO_ROOT / p).stat().st_size > 0)]
    assert not missing, f"Missing or empty deliverables: {missing}"
    stale_exp = sorted(p.name for p in (REPO_ROOT / "results").glob("exp*.csv"))
    assert not stale_exp, f"Orphan legacy exp*.csv files remain in results/: {stale_exp}"
    assert len(EXPECTED_FIGURES) == 6
    print(f"[PASS] All {len(required)} deliverables verified non-empty (0 orphan exp*.csv, {len(EXPECTED_FIGURES)} figures)")


def test_21_null_zero_fp_and_tex_sync(check_latex: bool = False):
    import pandas as pd

    d_rmt = pd.read_csv(REPO_ROOT / "results/calibration/null_calibration_rmt.csv")
    d_rc = d_rmt[(d_rmt["scenario"] == "Null_Control") & (d_rmt["gate"] == "RefCal-Gate")]
    assert len(d_rc) >= 15 and int((d_rc["k_pred"] > 0).sum()) == 0, (
        f"RMT null RefCal-Gate FP audit failed: {int((d_rc['k_pred'] > 0).sum())}/{len(d_rc)}"
    )

    d_cov = pd.read_csv(REPO_ROOT / "results/calibration/null_covariate_stress.csv")
    d_cov_null = d_cov[d_cov["is_null"] == True]
    assert len(d_cov_null) >= 19 and int((d_cov_null["matched_k"] > 0).sum()) == 0, (
        f"Covariate null stress audit failed: {int((d_cov_null['matched_k'] > 0).sum())}/{len(d_cov_null)}"
    )

    if check_latex:
        df_abl = pd.read_csv(REPO_ROOT / "results/benchmarks/ablations_five_mechanisms.csv")
        full_sub = df_abl[df_abl["variant"] == "CalGEP_Full"]
        f1_str = f"{full_sub['mixed50_macro_f1'].mean():.3f}"
        word_counts = {}
        for folder in ("elsevier_chemolab", "elsevier_cbc"):
            mdir = REPO_ROOT / "manuscript" / folder
            main_txt = (mdir / "main.tex").read_text(encoding="utf-8")
            supp_txt = (mdir / "supplementary.tex").read_text(encoding="utf-8")
            macro_txt = (mdir / "metrics_macros.tex").read_text(encoding="utf-8")
            combined_exp = main_txt + "\n" + supp_txt
            for m_k, m_v in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", macro_txt):
                combined_exp = re.sub(rf"\\{m_k}(?![A-Za-z])", m_v.replace("\\", r"\\"), combined_exp)
            assert f1_str in combined_exp, f"{folder} ablation table mismatch for CalGEP_Full: expected Mixed50 F1 {f1_str}"

            m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_txt, re.S)
            assert m_abs is not None, f"Could not locate abstract environment in {folder}/main.tex"
            abs_raw = m_abs.group(1)
            for m_k, m_v in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", macro_txt):
                abs_raw = re.sub(rf"\\{m_k}(?![A-Za-z])", m_v.replace("\\", r"\\"), abs_raw)
            abs_clean = re.sub(r"\\(?:textbf|texttt|textit|emph)\{([^}]*)\}", r"\1", abs_raw)
            abs_clean = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", abs_clean)
            abs_clean = re.sub(r"\\(?:mathrm|mathbf|mathcal)\{([^}]*)\}", r"\1", abs_clean)
            abs_clean = re.sub(r"\\[A-Za-z]+", " ", abs_clean)
            abs_clean = re.sub(r"[{}~$^_\\]", " ", abs_clean)
            abs_words = [w for w in re.split(r"\s+", abs_clean.strip()) if re.search(r"[A-Za-z0-9]", w)]
            assert len(abs_words) <= 250, f"{folder} Abstract exceeds 250-word limit: {len(abs_words)} words"
            word_counts[folder] = len(abs_words)

            hl_lines = [ln.strip() for ln in (mdir / "highlights.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert 3 <= len(hl_lines) <= 5 and all(len(ln) <= 85 for ln in hl_lines), (
                f"{folder} highlights.txt failed Elsevier 3-5 lines <=85 chars: {[len(x) for x in hl_lines]}"
            )
        print(
            f"[PASS] Verified 0/21 RMT Null FP, 0/19 Covariate Stress FP, CSV/LaTeX sync, "
            f"Highlights<=85 chars & Abstracts={word_counts}<=250 words"
        )
    else:
        print(f"[PASS] Verified 0/21 RMT Null FP and 0/{len(d_cov_null)} Covariate Stress FP (LaTeX sync skipped)")


def test_scripts_and_latex_hygiene():
    forbidden = (
        "n_perm=",
        "batch_align=",
        "_robust_gene_scale",
        "def fit_refcal_scalars(",
        "from src.",
        "lee2020_covid_pbmc.h5ad",
        "haber_hpoly.h5ad",
        "haber_salmonella.h5ad",
    )
    scripts = sorted(glob.glob(str(REPO_ROOT / "benchmarks/*.py"))) + sorted(glob.glob(str(REPO_ROOT / "figures/*.py")))
    assert len(scripts) >= 9, f"Expected >=9 modular benchmark/figure scripts, found {len(scripts)}"
    for path in scripts:
        py_compile.compile(path, doraise=True)
        txt = Path(path).read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Removed/legacy pattern {bad!r} found in {path}"

    manuscript_specs = [
        ("elsevier_chemolab", "\\bibliographystyle{elsarticle-num}"),
        ("elsevier_cbc", "\\bibliographystyle{elsarticle-harv}"),
    ]
    for folder, bib_style in manuscript_specs:
        mdir = REPO_ROOT / "manuscript" / folder
        for tex_name in ("main.tex", "supplementary.tex"):
            txt = (mdir / tex_name).read_text(encoding="utf-8")
            assert "**" not in txt, f"Unconverted Markdown bold ** found in {folder}/{tex_name}"
            assert "`" not in txt, f"Unconverted Markdown backtick found in {folder}/{tex_name}"
            assert "202610542114" not in txt, f"Removed grant ID leaked into {folder}/{tex_name}"
            assert "Funding acquisition" not in txt, f"Removed CRediT Funding acquisition leaked into {folder}/{tex_name}"
            for bad_claim in (
                "entire feasible band",
                "deterministic point",
                "Q blind",
                "stayed silent on \\FprFourHundredFrac",
                "remained \\DisjNullFPFrac\\ silent",
                "\\phi = 0.65",
            ):
                assert bad_claim not in txt, f"Overclaim/typo {bad_claim!r} leaked into {folder}/{tex_name}"
            dev_tags = re.findall(r"exp\d+[a-z]?", txt)
            assert not dev_tags, f"Developer ID tags {dev_tags[:5]} leaked into {folder}/{tex_name}"
        main_tex = (mdir / "main.tex").read_text(encoding="utf-8")
        assert "github.com/calgep/calgep" not in main_tex, f"Placeholder GitHub URL remains in {folder}/main.tex"
        for req_tok in (
            "{elsarticle}",
            "\\begin{keyword}",
            "CRediT authorship contribution statement",
            "did not receive any specific grant",
            "Declaration of generative AI and AI-assisted technologies in the writing process",
            bib_style,
        ):
            assert req_tok in main_tex, f"Missing Elsevier template/compliance token {req_tok!r} in {folder}/main.tex"

        # BibTeX exact citation hygiene: 0 missing, 0 uncited
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", (mdir / "references.bib").read_text(encoding="utf-8")))
        cited = set()
        for grp in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", main_tex):
            for k in grp.split(","):
                if k.strip():
                    cited.add(k.strip())
        assert not (cited - bib_keys), f"Missing BibTeX keys in {folder}: {sorted(cited - bib_keys)}"
        assert not (bib_keys - cited), f"Uncited BibTeX entries in {folder}: {sorted(bib_keys - cited)}"

    for meta_file in ("README.md", "CITATION.cff"):
        mtxt = (REPO_ROOT / meta_file).read_text(encoding="utf-8")
        assert "202610542114" not in mtxt, f"Removed grant ID leaked into {meta_file}"
    docs_dir = REPO_ROOT / "docs"
    if docs_dir.exists():
        for doc_path in sorted(docs_dir.glob("*.md")):
            dtxt = doc_path.read_text(encoding="utf-8")
            for stale_tok in ("/working_dir", "src/calgep.py", "experiments/"):
                assert stale_tok not in dtxt, f"Stale path {stale_tok!r} found in {doc_path.name}"
    print(f"[PASS] {len(scripts)} modular benchmark/figure scripts, dual Elsevier LaTeX suites ({len(bib_keys)}/{len(bib_keys)} BibTeX), and docs pass hygiene audit")


def test_pdf_camera_ready_hygiene():
    if not (shutil.which("pdftotext") and shutil.which("pdfinfo")):
        print("[SKIP] pdftotext/pdfinfo unavailable; skipping compiled PDF hygiene check")
        return

    for folder in ("elsevier_chemolab", "elsevier_cbc"):
        for pdf_name, max_pages in [("main.pdf", 28), ("supplementary.pdf", 22)]:
            pdf_path = REPO_ROOT / "manuscript" / folder / pdf_name
            assert pdf_path.exists(), f"Missing compiled PDF: {pdf_path}"
            info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
            pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
            assert pages <= max_pages, f"{folder}/{pdf_name} exceeded page limit: {pages} > {max_pages}"
            txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
            stale = re.findall(r"\b(?:v2\.3|v3\.0|v4\.0|v5\.0)\b", txt)
            assert not stale, f"Stale dev-version strings found in {folder}/{pdf_name}: {stale}"
            dev_tags = re.findall(r"\bexp\d+[a-z]?\b", txt)
            assert not dev_tags, f"Developer tags found in {folder}/{pdf_name}: {dev_tags[:5]}"
            for bad in ("??", "**", "TODO", "/working_dir", "202610542114"):
                assert bad not in txt, f"Found {bad!r} in compiled {folder}/{pdf_name}"
    print("[PASS] Compiled CILS & CBC Main + Supplement PDFs pass zero-stale-version & LaTeX hygiene audit")


def run_unit_suite():
    test_cholesky_nnls_equivalence()
    test_sparse_and_float32_equivalence()
    test_input_validation_and_edge_cases()
    test_calgep_null_novel_and_invariants()
    test_high_magnitude_singular_H_and_synthetic_guard()
    test_usage_matched_refcal_composition_shift()
    test_donor_block_single_and_multi_query()
    test_multinomial_gram_size_invariance()
    test_signed_readout_resilient_to_loss_of_function()
    test_cross_platform_rss_and_package_hygiene()
    test_strict_disjoint_split_and_centered_ols_invariants()
    test_shared_grand_mean_donor_block_and_scpnmf()
    test_ortho_hals_monotonic_and_tiny_donor()
    test_anndata_adapter()
    test_conic_transfer_strict_penalty_and_sparse_gram_equivalence()
    test_theorem1_kkt_leakage_and_energy_conservation()
    test_theorem2a_prevalence_centering_law()
    test_theorem2b_anchor_blocks_negative_transfer_and_recovers_cr()
    test_theorem3_exact_anchor_overlap_leakage_law()
    test_bbp_energy_conservation_and_radon_nikodym_weights()
    test_theorem3_multireference_beta_eff_law()
    test_m1_mixing_invariance_counterexample()
    test_m3_qr_nnls_zero_jitter_and_rank_deficient()
    test_m4_anova_donor_debiasing_unbiased_pretruncation()
    test_m2a_sketch_vs_exact_mean_interface()
    test_m5_true_signed_r_orientation()
    test_v2_first_principles_upgrades()
    test_cone_boundary_counterexample_distinct_from_theorem1_4()
    test_stage2_vs_stage3_orthogonal_background_mechanism()
    test_fixed_h_mcr_als_and_ref_q_gate()


def main():
    parser = argparse.ArgumentParser(description="CalGEP automated test and audit suite.")
    parser.add_argument("--unit", action="store_true", help="Run fast algorithmic/portability unit tests only.")
    parser.add_argument("--check-latex", action="store_true", help="Also verify frozen LaTeX numerical sync and PDF hygiene.")
    args = parser.parse_args()
    run_unit_suite()
    if not args.unit:
        test_deliverables_and_structure()
        test_21_null_zero_fp_and_tex_sync(check_latex=args.check_latex)
        test_scripts_and_latex_hygiene()
        if args.check_latex:
            test_pdf_camera_ready_hygiene()
    print("ALL TESTS PASSED.")


if __name__ == "__main__":
    main()
