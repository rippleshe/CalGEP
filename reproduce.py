"""Unified CalGEP reproducibility entrypoint (tests, quickstart, modular benchmarks, figures, LaTeX)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

BENCHMARK_MODULES = [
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


def _run(cmd: list[str], cwd: Path = REPO_ROOT) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def run_latex() -> None:
    if not (shutil.which("pdflatex") and shutil.which("bibtex")):
        raise RuntimeError("pdflatex and bibtex must be available on PATH to build PDFs.")
    for folder in ("elsevier_chemolab", "elsevier_cbc"):
        latex_dir = REPO_ROOT / "manuscript" / folder
        if not (latex_dir / "main.tex").exists():
            continue
        for stem in ("main", "supplementary"):
            _run(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"], cwd=latex_dir)
            aux_path = latex_dir / f"{stem}.aux"
            aux_text = aux_path.read_text(encoding="utf-8", errors="ignore") if aux_path.exists() else ""
            if "\\bibdata" in aux_text:
                _run(["bibtex", stem], cwd=latex_dir)
            _run(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"], cwd=latex_dir)
            _run(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"], cwd=latex_dir)
            for ext in (".aux", ".log", ".blg", ".out", ".fls", ".fdb_latexmk", ".synctex.gz", ".spl"):
                artifact = latex_dir / f"{stem}{ext}"
                if artifact.exists():
                    artifact.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="CalGEP unified reproduction runner.")
    parser.add_argument(
        "--mode",
        choices=["unit", "quick", "core", "figures", "latex", "all"],
        default="quick",
        help="Execution scope: unit | quick | core | figures | latex | all",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Optional OpenMP/BLAS thread limit (0 = use all available hardware).",
    )
    parser.add_argument(
        "--skip-missing-optional",
        action="store_true",
        help="Skip optional external R/Python baselines (cnmf/starcat/harmonypy) when absent.",
    )
    args = parser.parse_args()

    if args.threads and args.threads > 0:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = str(args.threads)

    py = sys.executable
    if args.mode == "unit":
        _run([py, "tests/test_calgep.py", "--unit"])
        _run([py, "tests/quickstart_anndata.py"])
        return

    if args.mode == "quick":
        _run([py, "tests/test_calgep.py"])
        _run([py, "tests/quickstart_anndata.py"])
        return

    if args.mode in ("core", "all"):
        for mod in BENCHMARK_MODULES:
            cmd = [py, mod]
            if args.skip_missing_optional and mod in {
                "benchmarks/null_and_donor_calibration.py",
                "benchmarks/fair_unified_baselines.py",
                "benchmarks/leakage_and_harmony.py",
            }:
                cmd.append("--skip-missing-optional")
            _run(cmd)

    if args.mode in ("figures", "all"):
        _run([py, "figures/build_all_figures.py"])
        _run([py, "-c", "from benchmarks.lib import sync_latex_macros_and_manifest; print(sync_latex_macros_and_manifest())"])

    if args.mode in ("latex", "all"):
        _run([py, "-c", "from benchmarks.lib import sync_latex_macros_and_manifest; print(sync_latex_macros_and_manifest())"])
        run_latex()

    if args.mode == "all":
        _run([py, "tests/test_calgep.py"])


if __name__ == "__main__":
    main()
