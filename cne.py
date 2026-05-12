import anndata as ad
import pandas as pd
from cntools.datasets import Dataset
from cntools.identification import CNE
from cntools.smoothing import NaiveSmooth
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PATH = "C:\\Users\\zuzka\\Documents\\diplomovka_data\\pdac_phenotypes.h5ad"
MIN_K = 2
MAX_K = 15
PLOTS_PER_FIG = 4

import os
import contextlib

@contextlib.contextmanager
def suppress_stdout_stderr():
    with open(os.devnull, "w") as fnull:
        with contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
            yield

def get_df(path):
    adata = ad.read_h5ad(path)

    df = adata.obs[[
        "X_centroid",
        "Y_centroid",
        "phenotype_merged",
        "imageid",
        "patient_id"
    ]].copy()

    df = df.rename(columns={
        "X_centroid": "X",
        "Y_centroid": "Y",
        "phenotype_merged": "CT",
        "imageid": "Image",
        "patient_id": "Sample"
    })

    df["Group"] = "All"
    df.insert(0, "CellID", df.index.astype(str))

    # force safe dtypes
    df["X"] = pd.to_numeric(df["X"], errors="coerce")
    df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
    df["CT"] = df["CT"].astype(str)
    df["Image"] = df["Image"].astype(str)
    df["Sample"] = df["Sample"].astype(str)
    df["Group"] = df["Group"].astype(str)

    # remove bad rows
    df = df.dropna(subset=["X", "Y"])
    df = df[df["CT"] != "nan"].copy()
    df = df[df["Image"] != "nan"].copy()
    df = df[df["Sample"] != "nan"].copy()

    # print(df.dtypes)
    # print(df.head())
    # print(df.shape)

    # small test data
    df = df.sample(20000, random_state=0).copy()

    return df

def build_dataset(df):
    for col in ["CT", "Image", "Sample", "Group", "CellID"]:
        df[col] = df[col].astype(str)

    ct_order = sorted(df["CT"].unique())

    # print(df.shape)
    # print(df[["Sample", "Image", "CT"]].head())
    # print(df[["Sample", "Image"]].drop_duplicates().head(10))

    ds = Dataset(df, ct_order)
    print("Dataset created")

    return ds

def run_cne(ds, cluster_count):
    cne = CNE(
        n_cns=cluster_count,
        perp=15,
        lam=0.25,
        seed=0,
        verbose=False
    )

    with suppress_stdout_stderr():
        cns = cne.fit(ds)

    print("CNE finished")
    return cne, cns

def run_smooth(cne, cns, ds, k):
    smoother = NaiveSmooth(
        ds=ds,
        n_cns=k,
        feats=cne.feats,
        s=3,
        verbose=False
    )

    with suppress_stdout_stderr():
        cns_smooth = smoother.fit(cns)

    print("Naive smoothing finished")
    return cns_smooth

def attach_labels(cns_smooth, df):
    rows = []

    for sample in cns_smooth:
        for image in cns_smooth[sample]:

            labels = cns_smooth[sample][image]

            # select the cells from df_small that belong to this sample and image
            df_img = df[
                (df["Sample"] == sample) &
                (df["Image"] == image)
            ].copy()

            # safety check
            if len(df_img) != len(labels):
                print(f"Mismatch in sample={sample}, image={image}: "
                      f"{len(df_img)} rows in df_small vs {len(labels)} labels")
                continue

            # attach one CN label to each cell
            for cell_id, ct, cn in zip(df_img["CellID"], df_img["CT"], labels):
                rows.append({
                    "CellID": cell_id,
                    "CT": ct,
                    "Sample": sample,
                    "Image": image,
                    "CN": int(cn)
                })

    cn_df = pd.DataFrame(rows)

    # print(cn_df.head())
    # print(cn_df.shape)
    # print(cn_df["CN"].value_counts().sort_index())

    return cn_df

def calculate_enrichments(cn_df):
    # counts
    counts = pd.crosstab(cn_df["CT"], cn_df["CN"])

    # global CT frequency
    F = cn_df["CT"].value_counts(normalize=True)

    enrichment = pd.DataFrame(index=counts.index, columns=counts.columns)

    for ct in counts.index:
        for cn in counts.columns:

            Cnt = counts.loc[ct, cn]
            Cn = counts[cn].sum()

            enrichment.loc[ct, cn] = np.log2((Cnt + F[ct]) / (Cn + 1)) - np.log2(F[ct])

    enrichment = enrichment.astype(float)

    print(enrichment.head())

    return enrichment

def create_plot(enrichment, ax, k, show_ylabels=True):
    sns.heatmap(
        enrichment,
        cmap="RdBu_r",
        center=0,
        ax=ax,
        cbar=True
    )

    ax.set_title(f"n_cns = {k}")
    ax.set_xlabel("CN")
    ax.set_ylabel("CT" if show_ylabels else "")

    if not show_ylabels:
        ax.set_yticklabels([])

    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=7, pad=2)


def run_pipeline(df, ds, ax, k, show_ylabels=True):
    cne, cns = run_cne(ds, k)
    cns_smooth = run_smooth(cne, cns, ds, k)
    cn_df = attach_labels(cns_smooth, df)
    enr = calculate_enrichments(cn_df)
    create_plot(enr, ax, k, show_ylabels=show_ylabels)


df = get_df(PATH)
ds = build_dataset(df)

for i, k in enumerate(range(MIN_K, MAX_K + 1)):

    if i % PLOTS_PER_FIG == 0:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()

    ax = axes[i % PLOTS_PER_FIG]

    show_ylabels = (i % PLOTS_PER_FIG) in [0, 2]

    print(f"Running CNE for k={k}")
    run_pipeline(df, ds, ax, k, show_ylabels=show_ylabels)

plt.show()
