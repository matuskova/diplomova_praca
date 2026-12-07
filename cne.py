"""
CN identification with CNTools (CNE, or one of the two k-means baselines), starting from an .h5ad file.
Produces the same outputs as spatial_lda_impl.py, so the two methods can be compared directly.

Environment: the same `cntools` conda environment (Python 3.8) as for spatial_lda_impl.py.
"""

import pickle
import re

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from settings import *

METHOD = "cne"                   # "cne"             - full CNE (distance weights + CF-IDF + spatial k-means)
                                 # "kmeans_weighted" - distance-weighted fractions + plain k-means
                                 # "cc"              - standard fractions of the CC_M nearest cells + k-means (Schurch)
N_CNS_LIST = [N_CNS]             # [N_CNS] -> the chosen K; K_SWEEP -> all K for choosing K

REUSE_RESULTS = True
N_PLOT_IMAGES = 6                # images per PNG; all images are drawn, over several files
SHOW_PLOTS = False


def safe_name(value, prefix):
    name = re.sub(r"[^0-9A-Za-z_]", "_", str(value))
    return prefix + name if name.isnumeric() else name


def read_input():
    adata = ad.read_h5ad(H5AD_PATH)
    obs = adata.obs
    xy = obs[[X_COL, Y_COL]].to_numpy()
    return adata, obs, xy


def load_table(obs, xy):
    """Build the CNTools table: Group, Sample, Image, X, Y, CT (one row per cell)."""

    df = pd.DataFrame(index=obs.index)
    df["Group"] = obs[GROUP_COL].astype(str).to_numpy() if GROUP_COL else "all"
    df["Image"] = obs[IMAGE_COL].astype(str).to_numpy()
    df["Image_orig"] = df["Image"]
    df["Sample"] = obs[SAMPLE_COL].astype(str).to_numpy() if SAMPLE_COL else df["Image"]
    df["X"], df["Y"] = xy[:, 0].astype(float), xy[:, 1].astype(float)
    df["CT"] = obs[CT_COL].astype(str).to_numpy()

    df = df.dropna(subset=["X", "Y"])
    df = df[(df["CT"] != "nan") & (df["Image"] != "nan") & (df["Sample"] != "nan")]

    if IMAGES_TO_USE is not None:
        df = df[df["Image"].isin([str(i) for i in IMAGES_TO_USE])]

    for col, prefix in [("Sample", "s"), ("Image", "i")]:
        safe = df[col].map(lambda v: safe_name(v, prefix))
        assert safe.nunique() == df[col].nunique(), f"{col} names collide after cleaning"
        df[col] = safe

    return df.sort_values(["Sample", "Image"], kind="stable")


CN_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#898781"]


def cn_colours(n_cns):
    if n_cns <= len(CN_COLOURS):
        return CN_COLOURS[:n_cns]
    return [plt.get_cmap("tab20")(i % 20) for i in range(n_cns)]


def finish(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def plot_composition(df, out_dir, tag):
    """Heatmap: which cell types make up each CN (each row sums to 1)."""
    comp = pd.crosstab(df["CN"], df["CT"], normalize="index")
    sizes = df["CN"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(1.5 + 0.6 * comp.shape[1], 1.5 + 0.45 * comp.shape[0]))
    im = ax.imshow(comp.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(comp.shape[0]):
        for j in range(comp.shape[1]):
            v = comp.iat[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "#0b0b0b")
    ax.set_xticks(range(comp.shape[1]))
    ax.set_xticklabels(comp.columns, rotation=45, ha="right")
    ax.set_yticks(range(comp.shape[0]))
    ax.set_yticklabels([f"CN {cn}  (n={sizes[cn]:,})" for cn in comp.index])
    ax.set_title("Cell-type composition of each cellular neighbourhood")
    fig.colorbar(im, ax=ax, label="fraction of cells in the CN", fraction=0.03, pad=0.02)
    finish(fig, out_dir / f"plot_cn_composition_{tag}.png")


def calculate_enrichments(df):
    """Enrichment score: log2 of (CT fraction in the CN) / (CT fraction overall)."""
    counts = pd.crosstab(df["CT"], df["CN"])
    F = df["CT"].value_counts(normalize=True)
    enrichment = pd.DataFrame(index=counts.index, columns=counts.columns, dtype=float)
    for ct in counts.index:
        for cn in counts.columns:
            Cnt = counts.loc[ct, cn]
            Cn = counts[cn].sum()
            enrichment.loc[ct, cn] = np.log2((Cnt + F[ct]) / (Cn + 1)) - np.log2(F[ct])
    return enrichment


def plot_enrichment(df, out_dir, tag, n_cns):
    enr = calculate_enrichments(df)
    enr.round(3).to_csv(out_dir / f"cn_enrichment_{tag}.csv")
    fig, ax = plt.subplots(figsize=(2 + 0.6 * enr.shape[1], 1.5 + 0.4 * enr.shape[0]))
    sns.heatmap(enr, cmap="RdBu_r", center=0, ax=ax, cbar=True)
    ax.set_title(f"CT enrichment per CN (n_cns = {n_cns})")
    ax.set_xlabel("CN")
    ax.set_ylabel("CT")
    finish(fig, out_dir / f"plot_cn_enrichment_{tag}.png")


def plot_maps(df, out_dir, tag, n_cns):
    """Spatial maps of all images, N_PLOT_IMAGES per PNG, each cell coloured by its CN."""
    all_groups = list(df.groupby("Image_orig", sort=False))
    n_files = int(np.ceil(len(all_groups) / N_PLOT_IMAGES))
    for part in range(n_files):
        groups = all_groups[part * N_PLOT_IMAGES:(part + 1) * N_PLOT_IMAGES]
        suffix = f"_part{part + 1}of{n_files}" if n_files > 1 else ""
        plot_map_page(groups, out_dir / f"plot_cn_maps_{tag}{suffix}.png", n_cns)


def plot_map_page(groups, path, n_cns):
    """One PNG with a grid of spatial maps (3 per row)."""
    colours = cn_colours(n_cns)
    n_cols = min(3, len(groups))
    n_rows = int(np.ceil(len(groups) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (image, d) in zip(axes.ravel(), groups):
        size = float(np.clip(20000 / len(d), 0.5, 12))      # smaller dots for bigger images
        ax.scatter(d["X"], d["Y"], c=[colours[cn] for cn in d["CN"]], s=size, linewidths=0)
        ax.set_aspect("equal")
        ax.invert_yaxis()                                   # image coordinates: y grows downwards
        ax.set_title(f"{image}  ({len(d):,} cells)", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=colours[cn], label=f"CN {cn}")
               for cn in range(n_cns)]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    smooth_txt = f", Naive Smoothing s={SMOOTH_S}" if SMOOTH else ""
    fig.suptitle(f"{method_title()} cellular neighbourhoods  (K={n_cns}{smooth_txt})")
    fig.tight_layout()
    finish(fig, path)


def make_plots(df, out_dir, tag, n_cns):
    plot_composition(df, out_dir, tag)
    plot_enrichment(df, out_dir, tag, n_cns)
    plot_maps(df, out_dir, tag, n_cns)


def method_title():
    return {"cne": f"CNE (perp={PERP}, lam={LAM})",
            "kmeans_weighted": f"k-means, distance-weighted fractions (perp={PERP})",
            "cc": f"k-means, standard fractions (m={CC_M})"}[METHOD]


def make_identifier(n_cns):
    from cntools.identification import CC, CNE
    if METHOD == "cne":
        return CNE(n_cns=n_cns, perp=PERP, lam=LAM, max_neighbors=MAX_NEIGHBORS, seed=SEED, verbose=False)
    if METHOD == "kmeans_weighted":
        # same distance weighting as CNE, but no CF-IDF (normalize=False) and no spatial term (lam=0)
        return CNE(n_cns=n_cns, perp=PERP, lam=0, max_neighbors=MAX_NEIGHBORS, normalize=False,
                   seed=SEED, verbose=False)
    if METHOD == "cc":
        return CC(n_cns=n_cns, m=CC_M, seed=SEED, verbose=False)
    raise ValueError(f"unknown METHOD {METHOD!r}")


def run_one_k(n_cns, ds, df, adata, out_dir):
    from cntools.datasets import dic_to_flat
    from cntools.smoothing import NaiveSmooth

    tag = make_tag(METHOD, n_cns)
    column = f"CN_{METHOD}_{n_cns}"
    result_csv = cells_csv(METHOD, n_cns)

    if REUSE_RESULTS and result_csv.exists():
        print(f"Found {result_csv} - skipping the fit, only plotting.")
        df_k = pd.read_csv(result_csv, index_col=0, dtype={"Image_orig": str, "CT": str})
        df_k.index = df_k.index.astype(str)
        adata.obs[column] = df_k["CN"].reindex(adata.obs.index).astype("Int64").astype(str)
        make_plots(df_k, out_dir, tag, n_cns)
        return

    # 4. CN identification (+ optional Naive Smoothing) -------------------------
    print(f"\nRunning {METHOD} for n_cns={n_cns}")
    identifier = make_identifier(n_cns)
    cns = identifier.fit(ds)                  # {sample: {image: [CN label per cell]}}
    if SMOOTH:
        cns = NaiveSmooth(ds=ds, n_cns=n_cns, feats=identifier.feats, s=SMOOTH_S, verbose=False).fit(cns)

    # 5. save ------------------------------------------------------------------
    pickle.dump(cns, open(out_dir / f"cns_{tag}.pkl", "wb"))

    df_k = df.copy()
    df_k["CN"] = dic_to_flat(cns)             # same order as df (sorted by Sample, Image)
    df_k.to_csv(result_csv)

    composition = pd.crosstab(df_k["CN"], df_k["CT"], normalize="index").round(3)
    composition.to_csv(out_dir / f"cn_composition_{tag}.csv")
    print("\nCells per CN:\n", df_k["CN"].value_counts().sort_index().to_string())
    print("\nCell-type composition per CN:\n", composition.to_string())

    adata.obs[column] = df_k["CN"].reindex(adata.obs.index).astype("Int64").astype(str)

    # 6. plots -----------------------------------------------------------------
    make_plots(df_k, out_dir, tag, n_cns)


def main():
    from cntools.datasets import Dataset

    out_dir = OUT_DIRS[METHOD]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. load ---------------------------------------------------------------
    adata, obs, xy = read_input()
    df = load_table(obs, xy)
    print(f"{len(df)} cells, {df['CT'].nunique()} cell types, "
          f"{df.groupby(['Sample', 'Image']).ngroups} images, {df['Sample'].nunique()} samples")

    # 3. CNTools dataset (built once, reused for every K) ------------------------
    ds = Dataset(df, ct_order=None)           # None -> cell types in alphabetical order
    pickle.dump(ds, open(out_dir / "ds.pkl", "wb"))

    for n_cns in N_CNS_LIST:
        run_one_k(n_cns, ds, df, adata, out_dir)

    # one h5ad with a CN column per K (cells that were filtered out get <NA>)
    adata.write_h5ad(out_dir / f"adata_{METHOD}.h5ad")
    print(f"\nDone. Results are in {out_dir.resolve()}")


if __name__ == "__main__":
    main()