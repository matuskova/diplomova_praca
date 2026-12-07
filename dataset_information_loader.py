import anndata as ad

adata = ad.read_h5ad("C:\\Users\\zuzka\\Documents\\diplomovka_data\\pdac_phenotypes.h5ad")

print(adata)
print("obs columns:", list(adata.obs.columns))
print("obsm keys:", list(adata.obsm.keys()))
print(adata.obs.head())

print(adata.obs["imageid"].value_counts().head(10))

print("overall:", (adata.obs["phenotype_merged"] == "Undefined").mean())
print((adata.obs["phenotype_merged"] == "Undefined").groupby(adata.obs["imageid"]).mean().describe())
