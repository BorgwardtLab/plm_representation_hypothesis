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
- Add the preprint / paper reference and DOI to the README citation once available.
