import anndata as ad

adata = ad.read_h5ad("C:\\Users\\zuzka\\Documents\\diplomovka_data\\pdac_phenotypes.h5ad")

print(adata)
print("obs columns:", list(adata.obs.columns))
print("obsm keys:", list(adata.obsm.keys()))
print(adata.obs.head())
