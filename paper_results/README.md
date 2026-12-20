# paper_results

Archived outputs of the runs reported in the paper. The main results come from the run profile `main` (`main/`);
the one-change and label-noise variants are in `<variant>/` (`tune`, `multilabel`, `risk`, `noise10`, `noise20`,
`notier3`). The tables, statistics and result figures of the paper are computed from these files (the token-length
statistics and the constant-predictor baseline are computed from the built dataset itself).

| Path | Contents |
|---|---|
| `main/repeats/seed_<42..51>/<model>/fold_results.json` | Ten repeats of Stratified Grouped 5-fold CV for the eight models and the two controls: per-fold metrics, `test_idx`, `y_true` / `y_pred` / sources |
| `main/loso/seed_<42..46>/<direction>/<model>/fold_results.json`, `main/loso/loso_summary.json` | Leave-one-source-out runs |
| `main/campaign_holdout/seed_<42..44>/<campaign>/<model>/fold_results.json`, `main/campaign_holdout/holdout_summary.json` | Leave-one-campaign-out runs (the seven CGT campaigns with at least 20 contracts) |
| `main/seed_study/seed_<43..46>/<model>/fold_results.json` | Training-seed study (folds of the first repeat; seed 42 is `main/repeats/seed_42`) |
| `main/ablation_singleton_groups/seed_42/<model>/fold_results.json` | First repeat with one group per SolidiFI file (grouping comparison) |
| `main/analysis/report.txt`, `analysis.json`, `main_table.csv`, `pairwise.csv` | Main statistics (output of `analyze_results.py`) |
| `main/analysis/with_controls.txt`, `with_controls.json` | The paper's tables with the two control models added (`control_rows.py`) |
| `main/analysis/additional_report.txt`, `additional_analysis.json`, `label_confidence_tiers.csv` | Label tiers, SmartBugs Curated vs. CGT, campaigns, input length, alternative aggregations, grouping comparison (`additional_analyses.py`) |
| `main/analysis/extra_checks.txt`, `extra_checks.json` | CGT per-class intervals, test-to-training-ratio sensitivity, majority-vote ensembles (`extra_checks.py`) |
| `main/analysis/fold_conventions.txt`, `fold_conventions.json` | Fold-level real-world tests under three macro-F1 class-set conventions; per-repeat comparisons (`fold_convention_check.py`) |
| `main/analysis/compiler_era.txt`, `compiler_era.json` | Results by compiler era of the real-world contracts (`compiler_era_check.py`) |
| `main/analysis/contamination_report.txt`, `contamination.json` | SmartBERT memorisation diagnostic, heuristic (`contamination_check.py`) |
| `main/analysis/smartbert_overlap.txt`, `smartbert_overlap.csv`, `smartbert_overlap_meta.json` | SmartBERT corpus-overlap check against its listed pre-training corpus (`smartbert_overlap_check.py`; the report labels contracts with and without detected overlap `exposed` and `unexposed`) |
| `main/analysis/permutation_importance/` | Permutation importance of the fused XGBoost model (`generate_permutation_importance.py`) |
| `main/analysis/label_crosscheck.txt`, `label_crosscheck.json` | Labels against the other assessment campaigns in CGT (`label_crosscheck.py`) |
| `main/analysis/summary.txt`, `summary.json` | Summary of the main run (`compare_runs.py main`) |
| `main/campaign_holdout/holdout_report.txt`, `holdout_report.json` | Campaign hold-out against the same contracts in the main run (`campaign_holdout_report.py`) |
| `main/external_dappscan/` | External test on 392 DAppSCAN contracts: `report.txt` / `report.json`, `test_contracts.json` (hashed contract identifiers only) and per-seed predictions for the four training settings (`external_eval.py`, `external_report.py`) |
| `main/figures/*.png` | Result figures (output of `plot_paper_figures.py`) |
| `main/manifests/synthetic_manifest.csv`, `main/manifests/reproducibility_manifest.csv` | Provenance of every SolidiFI file and every real-world candidate |
| `main/dataset_stats.json`, `main/dataset_stats.txt` | Composition of the benchmark and per-fold class counts (`gen_dataset_stats.py`) |
| `<variant>/repeats/seed_<42..44>/<model>/fold_results.json` | The six variants, three repeats each (`tune` also keeps the inner-search scores in `<model>/inner/`) |
| `<variant>/analysis/compare_vs_main.txt`, `compare_vs_main.json` | The variant against `main` on the same repeats and contracts (output of `compare_runs.py`) |
| `multilabel/manifests/` | Manifests of the multi-label build (adds the 465 multi-label CGT contracts; clone families formed over all contracts together; never scored) |
| `annotation/` | Blind re-annotation of 72 real-world contracts: instructions, key, the two annotators' sheets, `agreement.txt` / `agreement.json` (`make_annotation_sample.py score`) |

`*/eth2vec/compilation_stats.json` gives, per run, the number of contracts that compile to bytecode (ETH2Vec).

Regenerate the main statistics and figures from these files (after `setup_data.py` and `build_unified_dataset.py`,
which the analysis needs to map predictions to contracts):

```bash
UB_PROFILE=main python analyze_results.py    --results paper_results/main   # rewrites main/analysis/report.txt etc.
UB_PROFILE=main python plot_paper_figures.py --results paper_results/main   # writes main/paper_figures/
```

`compare_runs.py` and the other analysis scripts read `results/<run>/` by default; copy `main/` and `<variant>/` to
`results/main/` and `results/<variant>/` (or pass `--run paper_results/main`) to rerun them on the archive. The files
were produced on Windows and are stored byte for byte, so regenerating them elsewhere can differ in line endings
only.
