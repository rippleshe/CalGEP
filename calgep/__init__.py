"""CalGEP: Calibrated Open-Set Gene Program Mapping for Single-Cell Transcriptomics."""

from calgep.anndata_io import fit_calgep_anndata
from calgep.core import (
    build_reference_sketch,
    compute_novelty_score,
    compute_relative_novelty_score,
    fit_calgep,
    fit_nnls_batch,
    sketch_mean_vector,
    spectral_novelty_gate,
)
from calgep.synthetic import generate_openset_dataset

__all__ = [
    "build_reference_sketch",
    "compute_novelty_score",
    "compute_relative_novelty_score",
    "fit_nnls_batch",
    "fit_calgep",
    "fit_calgep_anndata",
    "sketch_mean_vector",
    "spectral_novelty_gate",
    "generate_openset_dataset",
]
__version__ = "1.0.5"
