# UnifiedBench: A Cross-Dataset Benchmark for Multi-Class Smart Contract Vulnerability Classification

Code and benchmark-construction pipeline for the paper:

> **UnifiedBench: A Cross-Dataset Benchmark for Multi-Class Smart Contract Vulnerability Classification**
> Mesut Ozdag, Enishan Sardogan, Necmeddin Gazel, Ali Karahaliloz, Crispen Chachengwa, Carlos Luengo,
> Ismail Rakip Karas, Fatih Kirisik
> Karabuk University; University of Central Florida

UnifiedBench is a clone-controlled benchmark for classifying Solidity smart contracts into six vulnerability
categories. It keeps a synthetic, bug-injection corpus strictly separate from real-world (human-written) contracts,
groups every
clone family (including all variants of the same SolidiFI base contract) before splitting, and evaluates eight
model families and two simple control models under one shared protocol: ten repeats of Stratified Grouped 5-fold
cross-validation, corrected resampled t-tests, clone-group bootstrap confidence intervals, a training-seed study, a
strict leave-one-source-out (LOSO) transfer experiment and a leave-one-campaign-out evaluation on the CGT contracts.

This repository contains the dataset-construction pipeline, the eight model implementations, the evaluation,
statistics and plotting scripts, and the archived outputs of the runs reported in the paper (`paper_results/`). It
does **not** bundle the third-party source datasets; `setup_data.py` downloads them at pinned versions.

## Dataset

The task is **vulnerability-type classification** among contracts already known to be flawed: each contract is
assigned exactly one of six DASP/SWC categories. There is no benign class.

Composition (1,080 contracts):

| Class (DASP / SWC)                       | SolidiFI (synthetic) | SmartBugs Curated | CGT        | Real-world | Total          |
|------------------------------------------|---------------------:|------------------:|-----------:|-----------:|---------------:|
| Access Control (SWC-105/106/108/112/115) | 50                   | 18                | 45         | 63         | 113            |
| Arithmetic (SWC-101)                     | 50                   | 15                | 207        | 222        | 272            |
| Front-Running (SWC-114)                  | 50                   | 4                 | 89         | 93         | 143            |
| Reentrancy (SWC-107)                     | 50                   | 30                | 79         | 109        | 159            |
| Time Manipulation (SWC-116)              | 50                   | 5                 | 116        | 121        | 171            |
| Unchecked Low-Level Calls (SWC-104)      | 100                  | 51                | 71         | 122        | 222            |
| **Total**                                | **350**              | **123**           | **607**    | **730**    | **1,080**      |

- **Synthetic corpus:** [SolidiFI](https://github.com/DependableSystemsLab/SolidiFI-benchmark), 50 base contracts,
  each injected once per weakness type (`Unchecked-Send` and `Unhandled-Exceptions` both map to Unchecked Low-Level
  Calls).
- **SmartBugs Curated:** [SmartBugs Curated](https://github.com/smartbugs/smartbugs-curated), canonical category
  folders (125 candidate files). 68 of the files are contracts deployed on Ethereum (Etherscan), the others hand-written
  examples from security write-ups, SWC-registry test cases and benchmark suites.
  *Annotation Leakage Prevention:* To prevent test-set ground-truth leakage, curators' annotation comments
  (`@vulnerable_at_lines`, `// <yes> <report> CATEGORY`) and general source comments are stripped from model inputs.
  *Multi-Label Resolution:* One contract (`0x627fa62…`) originally appeared under both Reentrancy and Unchecked
  Low-Level Calls with identical code; in alignment with the single-label classification protocol and the CGT
  multi-label exclusion policy (`--cgt-multilabel drop`), this ambiguous multi-label contract pair is excluded,
  yielding 123 single-label SmartBugs contracts.
- **CGT:** the [Consolidated Ground Truth](https://github.com/gsalzer/cgt), which consolidates published ground-truth
  sets, mostly from tool evaluations (Zeus, eThor, ContractFuzzer, EthRacer, …) whose contracts their authors assessed
  manually, and maps them to SWC codes. An entry is selected when its property holds, its SWC code maps onto the six
  classes, and it does not originate from SolidiFI or from CGT's own copy of SmartBugs Curated (those contracts are
  taken from SmartBugs directly). Its source file is the one CGT stores under the entry's source fingerprint
  `fp_sol`. CGT has one row per assessment (dataset entry, property), so the rows of a contract are merged into one
  label set; sources that differ only in the compiler-version pragma count as one contract, and their labels are
  merged. Of the 1,114 candidate sources, the 465 that carry more than one class are excluded
  (`--cgt-multilabel drop`, the default; `--cgt-multilabel keep` writes them to a separate multi-label variant,
  used by profile `multilabel`, where clone families are formed over all contracts together and the multi-label
  contracts are never scored), and 42 exact duplicates of already-kept files are removed, leaving
  607 single-label CGT contracts. 488 of them declare a compiler-version pragma, but 466 use constructs removed in
  Solidity 0.5, so the CGT part is almost entirely legacy code; a reliable time-disjoint evaluation could not be
  established from the available temporal metadata (a declared compiler version is not a creation or deployment date). Each CGT
  contract carries the label of the tool-evaluation campaign that assessed it (Zeus 225, ContractFuzzer 161,
  EthRacer 57, Doublade 56, eThor 27, CodeSmells 22, EverEvolvingG 21, others 38). Classes and campaigns are tied
  (92% of the CGT Arithmetic contracts come from Zeus, 97% of Time Manipulation from ContractFuzzer, 64% of
  Front-Running from EthRacer); the leave-one-campaign-out evaluation measures how much this matters.
- **Clone families (cross-validation groups):** built with Union-Find over the whole corpus. All SolidiFI files
  derived from the same base contract share a group; files with identical normalised source share a group; any two
  contracts whose word-level token sets have Jaccard similarity >= 0.80 share a group. This gives 593 groups
  (SolidiFI 35, real-world 558); no group mixes the two sources, and no group ever spans a
  fold boundary (asserted).

`paper_results/main/manifests/` holds the provenance manifests of the build: every SolidiFI file with its base
contract and group, and every real-world candidate with its origin, full CGT label set, SWC mapping, normalised
SHA-256 hash, group, inclusion decision and declared `solidity_pragma`. The exact upstream versions are the commits pinned in `setup_data.py` (the `dataset_version`
column of the manifest is informational).

**Note on SolidiFI:** the injected SolidiFI functions carry the weakness type in their identifiers (for example
`_re_ent`, `_tmstmp`, `_TOD`, `_intou`, `_unchk`, `bug_txorigin`). In every run profile each such
identifier is renamed to a neutral name (`sym1`, `sym2`, …, numbered per file) before any representation is computed,
so no identifier reveals the injected class (`train/text_utils.py`).

**Label-confidence tiers.** Every contract is assigned a provenance-based tier (`train/label_tiers.py`): Tier 1
(weakness location documented: all SolidiFI and SmartBugs Curated contracts), Tier 2 (asserted by one or more CGT
campaigns, not contradicted), Tier 3 (contested by another CGT campaign, or an interpretive SWC mapping). The
benchmark has 473 / 575 / 32 contracts in Tiers 1 / 2 / 3. The tiers describe provenance; they do not validate the
labels. The tier of every contract is in `paper_results/main/analysis/label_confidence_tiers.csv` (written by
`additional_analyses.py`), and `label_crosscheck.py` compares the labels with the other assessment campaigns in CGT's
consolidated table (`paper_results/main/analysis/label_crosscheck.txt`).

## Models

All models use the same folds, the same sample weights and the same run seed in every repeat. Every training
contract is weighted by the balanced weight of its class times a source factor that gives the SolidiFI and the
real-world part of the training split equal total weight. In the main run (profile `main`) every model uses a
predefined, model-specific training configuration kept fixed across folds and repetitions for reproducibility, so
comparisons hold under these fixed configurations, not under an equal compute budget or at each model's own optimum; the variant `tune` adds a nested hyperparameter search
(`train/tuning.py`) and changes nothing else.

| Key               | Model                | Representation                                                                 | Classifier                                   |
|-------------------|----------------------|--------------------------------------------------------------------------------|----------------------------------------------|
| `xgboost`         | XGBoost (fused)      | 406-d: 384-d `all-MiniLM-L6-v2` embedding + 22 regex static features, Gaussian-noise augmentation of the training split | XGBoost, 200 trees, depth 6, lr 0.1          |
| `smartembed`      | SmartEmbed-style     | Structural token stream, skip-gram Word2Vec (d=100), mean-pooled               | Random Forest, 100 trees                     |
| `eth2vec`         | ETH2Vec-style        | `solc`-compiled runtime bytecode, disassembled opcodes, PV-DM Doc2Vec (d=100); train and test vectors both inferred | RBF SVM (C=1)                                |
| `deepsolid`       | DeepSolid            | Fused 406-d vector, Gaussian-noise augmentation of the training split          | Dual-branch MLP (Tanh semantic / ReLU static)|
| `hybridvuldetect` | HybridVulDetect      | Fused 406-d vector, Gaussian-noise augmentation of the training split          | Dual-activation MLP (parallel ReLU / Tanh)   |
| `codebert`        | CodeBERT             | Comment-free source, up to six 510-token chunks, chunk probabilities averaged  | Fine-tuned `microsoft/codebert-base`         |
| `smartbert`       | SmartBERT            | Comment-free source, up to six 510-token chunks, chunk probabilities averaged  | Fine-tuned `web3se/SmartBERT-v3`             |
| `gnn`             | Contract-GCN         | Function/block graph, MiniLM node embeddings                                   | 2 x `GCNConv`, mean+max pooling, MLP head    |
| `tfidf_lr`        | control: lexical     | TF-IDF over word uni- and bigrams of the comment-free, identifier-neutralised source | Multinomial logistic regression        |
| `static_xgb`      | control: static      | The 22 regex static features of the fused vector alone (no embedding, no augmentation) | XGBoost, main XGBoost settings       |

**Control models.** `tfidf_lr` and `static_xgb` (`train/models/control_models.py`) show how far surface regularities
alone go. They use the same folds, inputs and sample weights as every other model, are never tuned, and are kept out
of the pairwise tests among the eight models.

Representations learned from data (Word2Vec, Doc2Vec, Transformer fine-tuning) are fitted inside each fold on the
training split only. ETH2Vec needs bytecode: it is trained only on contracts that compile with the `solc` version
selected for them (the closest to the declared pragma from the matrix 0.4.11 to 0.8.20; 0.4.24 when a source declares
no pragma). Non-compiling test contracts are still
scored with the fold's majority training class, so ETH2Vec is evaluated on exactly the same contracts as every
other model; `analyze_results.py` also compares all models on the compilable subset alone.

**Augmentation of the fused-feature models.** For XGBoost, DeepSolid and HybridVulDetect, every training instance of
five of the six classes (all except Unchecked Low-Level Calls) is replicated three times with additive Gaussian
noise (sigma = 0.01); see `apply_gaussian_augmentation` in `train/features/fused_features.py`. Only the training
split is augmented. DeepSolid and HybridVulDetect stop early (patience 15, at most 100 epochs) on a validation set
of about 10% of the training split that consists of whole clone families and is drawn **before** the augmentation; it
is never augmented, so it contains neither noisy copies of training contracts nor members of their clone families.
The test folds are never used for any choice.

**Leakage controls.** All comments are removed from every model input by a scanner that skips string literals
(`train/text_utils.py`), and the data loader aborts if any SmartBugs Curated annotation marker (`<yes> <report>`,
`@vulnerable_at_lines`, `@source:`, `@author:`) remains. Clone families never cross a fold boundary, and every learned
representation is fitted on the training split of a fold only.

**Input length.** CodeBERT and SmartBERT split each contract into 510-token chunks; contracts of up to six chunks
(3,060 tokens) are read in full, and for longer contracts six chunks are taken evenly spaced, always including the
first and the last (profile `risk` instead takes the six chunks with the most risk-related tokens). Each chunk carries 1/n of its contract's training weight, and the chunk probabilities are averaged
at test time. The `all-MiniLM-L6-v2` encoder reads 256 tokens at a time; its embedding is the mean over up to 16
evenly spaced 256-token chunks (about 4,000 tokens). 76% of the real-world contracts (88% of SmartBugs Curated, 74% of
CGT) are read in full by the Transformers.

**Run profiles.** The environment variable `UB_PROFILE` selects the configuration (`train/config.py`):

| Profile | Used for | Settings |
|---|---|---|
| `main` | main results | comment removal, chunked inputs, neutral SolidiFI identifiers, source-balanced weights |
| `tune` | one-change comparison | `main` + nested hyperparameter search |
| `multilabel` | one-change comparison | `main` + the 465 multi-label CGT contracts (clone families formed over all contracts together; one row per label, weight 1/number of labels; never scored) |
| `risk` | one-change comparison | `main` + risk-ranked chunk selection for long contracts |
| `noise10`, `noise20` | training-label noise | `main` with 10% / 20% of the real-world training labels of every fold replaced by a random other class (test labels never change) |
| `notier3` | contested labels | `main` with the 32 Tier 3 labels removed from training (they stay in the test folds) |

## Evaluation protocol

- **Cross-validation:** ten repeats of `StratifiedGroupKFold` (5 folds). Repeat r uses seed 42 + r for the split and
  for every stochastic component of every model, so each stochastic model is trained with ten seeds. All models of a
  repeat share the folds.
- **Fold-level results:** macro-F1 (primary), accuracy and Matthews correlation coefficient over the 50 fold
  estimates, with 95% confidence intervals from the corrected resampled t-statistic (Nadeau & Bengio 2003;
  Bouckaert & Frank 2004). Pairwise model comparisons use the same corrected test on paired per-fold differences,
  Holm-adjusted over the 28 pairs of the eight models. Macro-F1 follows scikit-learn: it averages over the classes
  present in the true or predicted labels, with `zero_division = 0`; `fold_convention_check.py` recomputes the
  fold-level tests under two alternative class-set conventions.
- **Per-source results** (SolidiFI, real-world, SmartBugs Curated, CGT): each repeat predicts every contract once;
  the out-of-fold predictions are pooled per repeat and averaged over repeats. 95% CIs and paired model differences
  come from a clone-group bootstrap (5,000 resamples, stratified by source), Holm-adjusted per subset. This bootstrap
  reflects the sampling of test contracts; the corrected t-test also reflects training-fold variability.
- **Per-repeat comparisons:** the pooled real-world macro-F1 of every model in each of the ten repeats (each repeat
  retrains every model on a new split with a new seed), reported descriptively (differences and win counts) without
  a significance test, because all repeats re-split the same contracts.
- **Training-seed study:** the five neural models are retrained with seeds 43–46 on the folds of the first repeat.
- **Leave-one-source-out:** train on all SolidiFI contracts and test on all real-world contracts, and the reverse,
  for seeds 42–46. In all LOSO runs, **no target-source contract is used during supervised fine-tuning / downstream training**,
  ensuring strict domain transfer separation while acknowledging that foundational encoders (e.g. CodeBERT, SmartBERT)
  may have encountered public smart contracts during generic unsupervised pre-training.
- **Leave-one-campaign-out:** for each of the seven CGT campaigns with at least 20 contracts, the test set is
  every CGT contract the campaign labelled, and the training set is every other contract whose clone family contains
  no test contract (seeds 42–44, `campaign_holdout_eval.py`). The score is compared with the same contracts'
  out-of-fold score under the main protocol; accuracy is used for single-class campaigns, macro-F1 otherwise.
- **One-change comparisons** (`compare_runs.py`): every variant profile is compared with `main` on the same three
  repeats (seeds 42–44) and the same contracts, as the difference in pooled macro-F1 with a 95% clone-group bootstrap
  interval (2,000 resamples). The interval covers the sampling of contracts, not training randomness; the
  training-seed study measures the latter.
- **Grouping comparison:** the first repeat retrained with one group per SolidiFI file instead of one per base
  contract.
- **SmartBERT corpus-overlap check** (`smartbert_overlap_check.py`): every benchmark contract is matched, by address and by
  token 5-gram containment, against the public corpus that SmartBERT-v3 lists as its pre-training data, and SmartBERT
  is compared with CodeBERT on the contracts with no detected overlap. Detected overlap is not proof of training-set
  membership, and no detected overlap does not prove a contract was unseen; the report labels the two groups
  `exposed` and `unexposed`.

## Results reported in the paper

Fold-level performance (mean ± SD over 50 folds; 95% CI of macro-F1 from the corrected t-statistic; the two
control models in italics):

| Model | Macro-F1 | 95% CI | Accuracy | MCC | s/fold |
|---|---:|---:|---:|---:|---:|
| SmartBERT | 0.757 ± 0.054 | [0.699, 0.814] | 0.760 | 0.708 | 218.7 |
| CodeBERT | 0.749 ± 0.057 | [0.689, 0.808] | 0.755 | 0.701 | 219.1 |
| *TF-IDF + LR (control)* | *0.735 ± 0.064* | *[0.667, 0.802]* | *0.742* | *0.687* | *1.2* |
| XGBoost (fused) | 0.704 ± 0.063 | [0.638, 0.770] | 0.715 | 0.652 | 9.2 |
| GNN (Contract-GCN) | 0.690 ± 0.063 | [0.624, 0.756] | 0.699 | 0.634 | 12.4 |
| *Static XGBoost (control)* | *0.687 ± 0.049* | *[0.636, 0.738]* | *0.692* | *0.624* | *0.5* |
| SmartEmbed | 0.655 ± 0.075 | [0.577, 0.734] | 0.666 | 0.590 | 3.7 |
| HybridVulDetect | 0.634 ± 0.073 | [0.557, 0.710] | 0.650 | 0.584 | 13.4 |
| DeepSolid | 0.618 ± 0.078 | [0.536, 0.700] | 0.636 | 0.569 | 13.8 |
| ETH2Vec | 0.570 ± 0.059 | [0.508, 0.633] | 0.585 | 0.494 | 28.0 |

Under the corrected t-test with Holm adjustment over the 28 pairs of the eight models, 14 differences are
significant: both Transformers against SmartEmbed, HybridVulDetect, DeepSolid and ETH2Vec; SmartBERT against the GNN;
XGBoost against ETH2Vec, DeepSolid and HybridVulDetect; and SmartEmbed and the GNN against ETH2Vec. SmartBERT and
CodeBERT do not differ significantly, and neither differs significantly from XGBoost.

Macro-F1 by source (out-of-fold predictions, mean over repeats; real-world 95% CI from the clone-group bootstrap):

| Model | All | SolidiFI | Real-world [95% CI] | SmartBugs | CGT | Real-world − SolidiFI |
|---|---:|---:|---:|---:|---:|---:|
| SmartBERT | 0.766 | 0.999 | 0.641 [0.595, 0.680] | 0.660 | 0.601 | −0.359 |
| CodeBERT | 0.759 | 1.000 | 0.623 [0.577, 0.663] | 0.620 | 0.580 | −0.377 |
| *TF-IDF + LR (control)* | *0.750* | *1.000* | *0.597 [0.543, 0.645]* | *0.639* | *0.550* | *−0.403* |
| *Static XGBoost (control)* | *0.697* | *0.926* | *0.572 [0.526, 0.612]* | *0.543* | *0.543* | *−0.354* |
| XGBoost | 0.717 | 0.973 | 0.568 [0.521, 0.608] | 0.583 | 0.519 | −0.405 |
| GNN | 0.704 | 0.984 | 0.547 [0.506, 0.582] | 0.480 | 0.521 | −0.437 |
| SmartEmbed | 0.672 | 0.933 | 0.505 [0.455, 0.549] | 0.415 | 0.472 | −0.428 |
| HybridVulDetect | 0.652 | 0.951 | 0.465 [0.425, 0.500] | 0.457 | 0.439 | −0.486 |
| DeepSolid | 0.638 | 0.931 | 0.456 [0.417, 0.492] | 0.465 | 0.427 | −0.475 |
| ETH2Vec | 0.582 | 0.840 | 0.430 [0.385, 0.469] | 0.329 | 0.404 | −0.411 |

The lexical control reaches 1.000 on SolidiFI although the SolidiFI identifiers are neutralised, so near-perfect
synthetic scores do not show detection ability beyond lexical cues; the model comparison rests on the real-world
contracts. There, SmartBERT and CodeBERT score above the lexical control by 0.044 [−0.008, 0.091] and
0.026 [−0.024, 0.073] (paired clone-group bootstrap), differences that are not significant, and the 22 static
features alone score as high as the full XGBoost model.

Leave-one-source-out macro-F1 (mean over five seeds): trained on SolidiFI only, the eight models reach 0.13–0.26 on
real-world contracts; trained on real-world contracts only, they reach 0.18–0.44 on SolidiFI.

Leave-one-campaign-out (mean accuracy of the ten models on a campaign's contracts, out-of-fold under the main
protocol → campaign held out, seeds 42–44): Zeus 0.68 → 0.07, ContractFuzzer 0.68 → 0.12, EthRacer 0.52 → 0.00,
eThor 0.35 → 0.07, Doublade 0.27 → 0.19, EverEvolvingG 0.23 → 0.18, CodeSmells 0.14 → 0.12. Much of the real-world
cross-validation score therefore depends on having seen contracts of the same campaign in training.

External test on 392 audit-labelled DAppSCAN contracts (macro-F1, three seeds pooled): trained on the whole
benchmark, the models reach 0.16–0.22 (ETH2Vec 0.08), close to their own chance levels (0.12–0.15); trained within
DAppSCAN by grouped cross-validation, the best model reaches 0.32. The ranking of the models does not carry over:
the Transformers are not better than the lexical control (`paper_results/main/external_dappscan/report.txt`).

Blind re-annotation of 72 real-world contracts by two annotators: inter-annotator agreement 0.64 (Cohen's
κ = 0.57); agreement with the benchmark label 0.88 / 1.00 on SmartBugs Curated and 0.43 / 0.57 on CGT Tier 2;
both annotators chose another label for nine CGT Tier 2 contracts (`paper_results/annotation/agreement.txt`).

The campaign results are in `paper_results/main/campaign_holdout/holdout_summary.json`, the one-change and
label-noise comparisons in `paper_results/<variant>/analysis/compare_vs_main.txt`, and the full statistics in
`paper_results/main/analysis/`:

| File | Contents |
|---|---|
| `report.txt` | pairwise tests, per-source and per-class F1, compilable-subset comparison, seed study, LOSO |
| `with_controls.txt` | the paper's tables with the two control models added |
| `additional_report.txt` | label-confidence tiers, SmartBugs Curated vs. CGT, CGT campaigns, input length, alternative aggregations, grouping comparison |
| `extra_checks.txt` | CGT per-class intervals, test-to-training-ratio sensitivity, majority-vote ensemble |
| `contamination_report.txt` | SmartBERT masked-language-model memorisation diagnostic (heuristic, not a membership test) |
| `smartbert_overlap.txt`, `smartbert_overlap.csv` | SmartBERT corpus-overlap check: matches with its listed pre-training corpus, SmartBERT vs. CodeBERT on the contracts with no detected overlap (labelled `unexposed` in the report) |
| `fold_conventions.txt` | fold-level real-world tests under three macro-F1 class-set conventions; per-repeat comparisons |
| `compiler_era.txt` | results by compiler era of the real-world contracts |
| `label_crosscheck.txt` | labels against the other assessment campaigns in CGT |
| `permutation_importance/` | permutation importance of the fused XGBoost model |

## Repository layout

```
.
├── setup_data.py                    # download the three source corpora (pinned commits) into data/
├── build_unified_dataset.py         # CGT selection, dedup, clone grouping, build the benchmark + manifests
├── gen_dataset_stats.py             # dataset and per-fold statistics
├── run_queue.py                     # runs all experiments of a profile in order (resumable)
├── progress.py                      # shows how many folds of a run are finished
├── run_all.py                       # train/evaluate the eight models, repeated grouped 5-fold CV
├── cross_source_eval.py             # leave-one-source-out (LOSO) transfer experiment, several seeds
├── campaign_holdout_eval.py         # leave-one-campaign-out evaluation on the CGT contracts
├── compare_runs.py                  # a variant against main on the same repeats (clone-group bootstrap)
├── analyze_results.py               # corrected repeated-CV t-tests, cluster-bootstrap CIs, LOSO summary
├── additional_analyses.py           # label tiers, SmartBugs vs. CGT, input length, alternative aggregations
├── extra_checks.py                  # CGT per-class CIs, ratio sensitivity of the t-test, majority-vote ensemble
├── contamination_check.py           # SmartBERT masked-language-model memorisation diagnostic
├── smartbert_overlap_check.py       # SmartBERT corpus-overlap check against its listed pre-training corpus
├── fold_convention_check.py         # fold-level tests under alternative macro-F1 class-set conventions
├── label_crosscheck.py              # labels against the other assessment campaigns in CGT
├── generate_permutation_importance.py  # permutation importance for the fused XGBoost model (grouped folds)
├── compiler_era_check.py            # results by compiler era of the real-world contracts
├── control_rows.py                  # the paper's tables with the two control models added (same seeds and folds)
├── campaign_holdout_report.py       # campaign hold-out against the same contracts in the main run
├── build_dappscan_testset.py        # external test set from a DAppSCAN checkout (not redistributed)
├── external_eval.py                 # train on the benchmark (or a part of it), test on DAppSCAN; within-DAppSCAN CV
├── external_report.py               # statistics of the external test (group bootstrap, chance levels, robustness)
├── make_annotation_sample.py        # blind re-annotation: draw the stratified sample, score the two annotators
├── plot_paper_figures.py            # the paper's result figures
├── requirements.txt
├── paper_results/                   # archived outputs of the runs reported in the paper (see below)
└── train/
    ├── config.py                    # paths, labels, seeds, run profiles, model hyperparameters
    ├── data_loader.py               # reads the benchmark and manifests, annotation check
    ├── text_utils.py                # comment removal, annotation check, SolidiFI identifier renaming, risk-ranked chunks
    ├── tuning.py                    # nested hyperparameter search (profile tune)
    ├── label_tiers.py               # provenance-based label-confidence tiers
    ├── evaluate.py                  # StratifiedGroupKFold splits, metrics, result persistence
    ├── features/                    # fused, AST/token and opcode feature extractors
    └── models/                      # the eight model implementations and the two control models
```

## Getting started

### Requirements

- Python 3.10 or newer, and the `git` command-line client (used by `setup_data.py`).
- A CUDA GPU is strongly recommended for the two Transformer models and the GNN; the reported timings were measured
  on a single RTX 4070 Ti. Everything also runs on CPU, only much more slowly.
- An internet connection on the first run: source corpora are downloaded from GitHub, model checkpoints
  (`microsoft/codebert-base`, `web3se/SmartBERT-v3`, `all-MiniLM-L6-v2`) from the Hugging Face Hub, and `py-solc-x`
  downloads the `solc` compilers used by ETH2Vec.

### Install

```bash
pip install -r requirements.txt
```

Install a `torch` build that matches your CUDA version first if you want GPU training, and make sure
`torch-geometric` matches your installed `torch` (see the notes in `requirements.txt`).

### Run the pipeline

Run the steps from the repository root, in order. Set `UB_PROFILE=main` and `PYTHONHASHSEED=0` so that the
Word2Vec and Doc2Vec models are repeatable (bash: `export UB_PROFILE=main PYTHONHASHSEED=0`; PowerShell:
`$env:UB_PROFILE = "main"; $env:PYTHONHASHSEED = 0`). `run_queue.py` sets both itself from its argument. `main` is
also the default profile.

```bash
# 1. Download SolidiFI, SmartBugs Curated and CGT at the pinned commits into data/
python setup_data.py

# 2. Build the benchmark (data/synthetic_benchmark/, data/expanded_real_world_set/ with their manifests) and its
#    multi-label variant (data/*_multilabel/, for profile multilabel)
python build_unified_dataset.py
python build_unified_dataset.py --cgt-multilabel keep

# 3. Dataset / per-fold statistics -> results/dataset_stats.{json,txt}
python gen_dataset_stats.py

# 4. All experiments of the main protocol -> results/main/: ten repeats of grouped 5-fold CV (seeds 42..51),
#    leave-one-source-out transfer (seeds 42..46), leave-one-campaign-out (seeds 42..44), training-seed study
#    (seeds 43..46 on the folds of the first repeat) and the grouping comparison (one group per SolidiFI file)
python run_queue.py main

# 5. One-change and label-noise variants (three repeats each) -> results/<variant>/, and their comparison
#    with main -> results/<variant>/analysis/compare_vs_main.txt
python run_queue.py tune                 # likewise multilabel, risk, noise10, noise20, notier3
python compare_runs.py tune

# 6. Statistics -> results/main/analysis/
python analyze_results.py --results results/main   # report.txt, analysis.json, main_table.csv, pairwise.csv
python control_rows.py                     # with_controls.txt / .json
python additional_analyses.py              # additional_report.txt, label_confidence_tiers.csv
python extra_checks.py                     # extra_checks.txt
python contamination_check.py              # contamination_report.txt
python fold_convention_check.py            # fold_conventions.txt
python compiler_era_check.py               # compiler_era.txt
python campaign_holdout_report.py          # campaign_holdout/holdout_report.txt
python label_crosscheck.py                 # results/label_crosscheck.txt
#    SmartBERT corpus-overlap check: needs web3_all.sql.gz (about 413 MB) from the Hugging Face dataset
#    web3se/smart-contract-intent-vul-dataset, which is not redistributed here
python smartbert_overlap_check.py --dump <path>/web3_all.sql.gz   # smartbert_overlap.txt / .csv

# 7. Permutation importance of the fused XGBoost model
python generate_permutation_importance.py --out results/main/analysis/permutation_importance

# 8. Result figures -> results/main/paper_figures/
python plot_paper_figures.py --results results/main

# 9. External test on DAppSCAN (audit-labelled; not redistributed). Clone
#    https://github.com/InPlusLab/DAppSCAN (the paper used commit 66a5661), then
python build_dappscan_testset.py --dappscan <path>/DAppSCAN   # data/external_dappscan/ (392 contracts + manifest)
python external_eval.py                                      # results/main/external_dappscan/, seeds 42..44
python external_report.py                                    # results/main/external_dappscan/report.txt / .json

# 10. Blind re-annotation of 72 real-world contracts: 'sample' writes the anonymised contracts, key and two blank
#     sheets; after both annotators have filled in their sheet, 'score' writes agreement.txt / .json
python make_annotation_sample.py score --out paper_results/annotation
```

Every stage is resumable: finished folds are checkpointed, so rerunning the same command continues where it stopped
(create a file named `STOP` in the repository root to pause after the current fold; `python progress.py results/main`
shows the progress). `run_all.py` can also be called directly and accepts `--models`, `--skip`, `--repeats`, `--seeds`
and `--overwrite`. The grouping comparison is, per model, the mean fold macro-F1 in
`ablation_singleton_groups/seed_42/<model>` minus that in `repeats/seed_42/<model>`.

## Reproducing the paper's numbers

**From the archived outputs.** `paper_results/` holds the per-fold predictions of every run in the paper and their
analysis outputs (see `paper_results/README.md`): the main run in `paper_results/main/` (`repeats/`, `loso/`,
`campaign_holdout/`, `seed_study/`, `ablation_singleton_groups/`, `analysis/`, `manifests/`, `external_dappscan/`),
the variants in `paper_results/<variant>/`, and the blind re-annotation in `paper_results/annotation/`. After steps
1–2 above (the analysis needs the built dataset to map predictions to contracts):

```bash
python analyze_results.py    --results paper_results/main   # rewrites paper_results/main/analysis/report.txt etc.
python plot_paper_figures.py --results paper_results/main   # writes paper_results/main/paper_figures/
```

`compare_runs.py`, the campaign summary and the analysis scripts of step 6 read `results/<run>/` by default; to rerun
them on the archive, copy `paper_results/main/` and `paper_results/<variant>/` to `results/main/` and
`results/<variant>/` first, or pass `--run paper_results/main`. The permutation-importance figure is
`paper_results/main/analysis/permutation_importance/plots/perm_importance_top20.png` (step 7). The archive was
produced on Windows and is stored byte for byte (`.gitattributes`), so files regenerated on other systems can differ
in line endings only.

**By retraining.** Steps 1–2 rebuild exactly the same 1,080 contracts, labels and clone groups
(the manifests are identical). Retraining gives numbers close to, but not bit-identical with, the archived ones: GPU kernels for the
Transformers and the GCN are not fully deterministic, results can differ across library versions and hardware, and
the archived runs used copies of the SolidiFI and SmartBugs files with Windows (CRLF) line endings, whereas
`setup_data.py` downloads the files with the line endings stored in their repositories. This affects only the raw
text the models read, not the dataset composition. The measured seed-to-seed variation is reported in the paper.

The archived runs used Python 3.10 with torch 2.7.1 (CUDA 11.8), transformers 5.5.0, sentence-transformers 5.5.0,
gensim 4.4.0, xgboost 3.2.0, scikit-learn 1.7.2, numpy 2.2.5, scipy 1.15.2, torch-geometric 2.7.0, matplotlib
3.10.1, py-solc-x 2.0.5 and pyevmasm 0.2.3, and the Hugging Face checkpoints `web3se/SmartBERT-v3` (revision
`2f9f8f16`), `microsoft/codebert-base` (`3b0952fe`) and `sentence-transformers/all-MiniLM-L6-v2` (`1110a243`).

## Outputs

Scripts write to `results/` (created on demand and excluded from version control):

| Path                                                        | Produced by                           |
|-------------------------------------------------------------|---------------------------------------|
| `results/dataset_stats.json`, `dataset_stats.txt`           | `gen_dataset_stats.py`                |
| `results/main/repeats/seed_<s>/<model>/fold_results.json`   | `run_queue.py main` (`run_all.py`)    |
| `results/main/seed_study/seed_<s>/<model>/fold_results.json` | `run_queue.py main` (seed study)     |
| `results/main/loso/seed_<s>/<direction>/<model>/fold_results.json`, `loso_summary.json` | `run_queue.py main` (`cross_source_eval.py`) |
| `results/main/ablation_singleton_groups/seed_42/<model>/fold_results.json` | `run_queue.py main` (grouping comparison) |
| `results/main/campaign_holdout/seed_<s>/<campaign>/<model>/fold_results.json`, `holdout_summary.json` | `run_queue.py main` (`campaign_holdout_eval.py`) |
| `results/<variant>/repeats/seed_<s>/<model>/fold_results.json` | `run_queue.py <variant>` |
| `results/<variant>/analysis/compare_vs_main.txt`, `.json` | `compare_runs.py <variant>` |
| `results/<run>/eth2vec/compilation_stats.json`              | `run_all.py` (ETH2Vec: number of contracts that compile) |
| `results/main/analysis/report.txt`, `analysis.json`, `main_table.csv`, `pairwise.csv` | `analyze_results.py --results results/main` |
| `results/main/analysis/with_controls.txt`, `additional_report.txt`, `label_confidence_tiers.csv`, `extra_checks.txt`, `contamination_report.txt`, `fold_conventions.txt`, `compiler_era.txt`, `smartbert_overlap.txt`, `smartbert_overlap.csv` | `control_rows.py`, `additional_analyses.py`, `extra_checks.py`, `contamination_check.py`, `fold_convention_check.py`, `compiler_era_check.py`, `smartbert_overlap_check.py` |
| `results/main/analysis/permutation_importance/` | `generate_permutation_importance.py --out results/main/analysis/permutation_importance` |
| `results/main/campaign_holdout/holdout_report.txt`, `.json` | `campaign_holdout_report.py` |
| `results/label_crosscheck.txt`, `.json`                     | `label_crosscheck.py`                 |
| `data/external_dappscan/`; `results/main/external_dappscan/` (`report.txt`, `report.json`, per-seed predictions) | `build_dappscan_testset.py`, `external_eval.py`, `external_report.py` |
| `<out>/contracts/`, `key.csv`, `sheet_annotator{1,2}.csv`, `agreement.txt`, `agreement.json` | `make_annotation_sample.py sample` / `score` |
| `results/main/paper_figures/*.png`                          | `plot_paper_figures.py --results results/main` |

## Data and licensing

The code in this repository (everything except the third-party corpora and checkpoints listed below) is released
under the [MIT License](LICENSE).

This repository does not redistribute third-party contracts. `setup_data.py` downloads SolidiFI, SmartBugs Curated
and CGT directly from their upstream repositories, and each corpus remains under its own license. The DAppSCAN
collection has no license of its own, and many of its files keep the license of their original project, so
it is not redistributed and must be obtained from [its repository](https://github.com/InPlusLab/DAppSCAN); `paper_results/main/external_dappscan/` holds only
contract identifiers (hashed), labels and predictions. For the same reason, the re-annotation archive holds the key and the two sheets but not
the anonymised contracts, which `make_annotation_sample.py sample` regenerates from the built dataset. Note in
particular that the CGT Solidity sources retain the license they were published under on Etherscan. Please check
the upstream licenses before redistributing any built dataset.

## Citation

If you use UnifiedBench, please cite the paper:

<!-- Replace with the journal entry (journal, volume, DOI) once the paper is published. -->
```bibtex
@misc{unifiedbench,
  title  = {UnifiedBench: A Cross-Dataset Benchmark for Multi-Class Smart Contract Vulnerability Classification},
  author = {Ozdag, Mesut and Sardogan, Enishan and Gazel, Necmeddin and Karahaliloz, Ali and Chachengwa, Crispen and Luengo, Carlos and Karas, Ismail Rakip and Kirisik, Fatih},
  year   = {2026},
  note   = {Manuscript submitted for publication}
}
```

## Acknowledgements

We thank the maintainers of [SolidiFI](https://github.com/DependableSystemsLab/SolidiFI-benchmark),
[SmartBugs Curated](https://github.com/smartbugs/smartbugs-curated) and the
[Consolidated Ground Truth](https://github.com/gsalzer/cgt) for making their data publicly available, and the
developers of [`web3se/SmartBERT-v3`](https://huggingface.co/web3se/SmartBERT-v3) for releasing their checkpoint.
