# TODO

- **Data root as a setting.** The notebooks, scripts and `helper_functions.py` hardcode
  `/Volumes/pool-xenos/Data` (and `/Volumes/pool-xenos/Results` for the pLDDT table);
  the README asks readers to symlink it. Replace with a single `DATA_ROOT` environment
  variable (default to the current path) read in one place and used everywhere.
- **Whitening control.** Add the ZCA / all-but-the-top robustness control
  (`zca_control` package, report and summary tables) as an optional last step once the
  main pipeline is documented and tested end to end.
- **pLDDT downloader.** The script that built `alphafold_plddt_all_species.csv` from the
  AlphaFold DB API is not in the repo; recover or rewrite it.
- **UniRef50 cluster sizes.** `representational_disagreement.ipynb` and
  `supplementary_figures.ipynb` read `.cache/uniref50_cluster_size.pkl` (dict accession ->
  UniRef50 member count, 100,122 pool proteins, UniProt release 2026_03). The script that
  built it from UniProt's ID-mapping table is not in the repo; rewrite it (e.g. via the
  UniProt REST `uniref` endpoint) and add it to the README, or ship the pickle.
- **Five-family grouping.** `main_figures.ipynb` now uses five PLM families (ProtT5 on its
  own). Still to do: the same relabelling in `supplementary_figures.ipynb`, drop the Mantel
  P from the Figure 2 subtitle, and recompute the cross-family Mantel rho for 43 pairs.
- Update the README citation when the paper is published.
