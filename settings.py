"""
Shared settings for all CN scripts (cne.py, spatial_lda_impl.py, ari_vs_k.py, ari_matrix.py).
Change a value here and every script uses it. Keep this file in the same folder as the scripts.
"""

from pathlib import Path

# --- paths -----------------------------------------------------------------------
DATA_DIR = Path("C:\\Users\\zuzka\\Documents\\diplomovka_data")
H5AD_PATH = DATA_DIR / "pdac_phenotypes.h5ad"

OUT_DIRS = {
    "cc": DATA_DIR / "cne_out",
    "kmeans_weighted": DATA_DIR / "cne_out",
    "cne": DATA_DIR / "cne_out",
    "spatial_lda": DATA_DIR / "spatial_lda_out",
}
COMPARISON_OUT_DIR = DATA_DIR / "comparison_out"

# --- columns in adata.obs -----------------------------------------------------------
CT_COL = "phenotype_merged"
IMAGE_COL = "imageid"
SAMPLE_COL = "patient_id"
GROUP_COL = None
X_COL, Y_COL = "X_centroid", "Y_centroid"

# --- which cells -------------------------------------------------------------------
IMAGES_TO_USE = ["combined_H-7"] # e.g. ["combined_H-7"] for a quick test; None -> all images

# --- number of CNs -------------------------------------------------------------------
N_CNS = 9                        # the chosen K, used for the method comparison
K_SWEEP = list(range(5, 21))     # K values tried when choosing K
SEED = 0

# --- k-means, standard fractions (CC) ---------------------------------------------------
CC_M = 10                        # number of nearest cells (incl. the cell itself)

# --- CNE and k-means, distance-weighted fractions ------------------------------------------
PERP = 15                        # perplexity (effective number of neighbours)
LAM = 0.25                       # CNE only: spatial regulariser in k-means
MAX_NEIGHBORS = 30               # neighbours considered per cell

# --- Naive Smoothing (cc, kmeans_weighted, cne) -------------------------------------------
SMOOTH = False
SMOOTH_S = 3                     # CN instances smaller than this get merged

# --- Spatial-LDA ---------------------------------------------------------------------
EPS = 50                         # neighbourhood radius
B = 0.025                        # Laplace scale b
N_PROCESSES = 4                  # must be >= 2 (CNTools crashes with 1)


# --- file names (built from the settings above, so they always match) ------------------------
def make_tag(method, n_cns):
    """The settings part of every output file name, e.g. 'n_cns=9_perp=15_lam=0.25'."""
    settings = {
        "cc": f"m={CC_M}_cc",
        "kmeans_weighted": f"perp={PERP}_kmeans_weighted",
        "cne": f"perp={PERP}_lam={LAM}",
        "spatial_lda": f"eps={EPS}_b={B}",
    }[method]
    smooth = f"_smooth_s={SMOOTH_S}" if SMOOTH and method != "spatial_lda" else ""
    return f"n_cns={n_cns}_{settings}{smooth}"


def cells_csv(method, n_cns):
    """Path of the per-cell result file of one method at one K."""
    return OUT_DIRS[method] / f"cells_{make_tag(method, n_cns)}.csv"
