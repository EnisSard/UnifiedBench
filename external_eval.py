"""
external_eval.py
----------------
External test on DAppSCAN (built by build_dappscan_testset.py): every model is
trained on benchmark contracts and tested on the DAppSCAN files, which are never
used for training, tuning or model selection. Three training sets per seed:

  benchmark   all benchmark contracts (SolidiFI + real-world)
  solidifi    SolidiFI only
  realworld   real-world contracts only (SmartBugs Curated + CGT)
and, as a reference for how learnable the DAppSCAN labels are from single files,
  dappscan_cv 5-fold cross-validation WITHIN DAppSCAN (grouped by DAppSCAN group,
              stratified by class; no benchmark contract in training)

Model settings are those of the active profile (main = the protocol of the paper). DAppSCAN files are preprocessed like the real-world benchmark contracts
(comments removed, identifiers kept) and carry the source tag 'dappscan'. They are
appended after the benchmark contracts and appear only on the test side, so the
training data of every model is exactly the chosen benchmark subset.

    UB_PROFILE=main PYTHONHASHSEED=0 python external_eval.py [--seeds 42 43 44] [--models ...]

Outputs (resumable: finished models are skipped; a STOP file stops cleanly):
    results/<profile>/external_dappscan/seed_<s>/<train>_to_dappscan/<model>/fold_results.json
    results/<profile>/external_dappscan/summary.json        macro-F1 per model / training set / seed
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from train.config import (DATA_DIR, RESULTS_DIR, LABEL2IDX, PROFILE, set_seed, set_results_dir, set_groups,
                          StopRequested)
from train.data_loader import load_records
from train.evaluate import get_cv_splits
from train.text_utils import strip_comments, assert_no_annotations
from cross_source_eval import _run, MODELS

EXT_DIR = DATA_DIR / "external_dappscan"
TRAIN_SETS = {"benchmark": ("solidifi", "realworld"), "solidifi": ("solidifi",), "realworld": ("realworld",),
              "dappscan_cv": None}


def load_dappscan():
    texts, labels, groups, names = [], [], [], []
    with (EXT_DIR / "manifest.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["inclusion_decision"] != "Included":
                continue
            p = EXT_DIR / row["category"] / row["contract_identifier"]
            texts.append(strip_comments(p.read_text(encoding="utf-8", errors="ignore")))
            labels.append(LABEL2IDX[row["category"]])
            groups.append("dappscan:" + row["group_identifier"])
            names.append(row["contract_identifier"])
    assert_no_annotations(texts, names)
    return texts, labels, groups, names


def main():
    ap = argparse.ArgumentParser(description="Train on benchmark contracts, test on DAppSCAN.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--train-sets", nargs="+", choices=list(TRAIN_SETS), default=list(TRAIN_SETS))
    ap.add_argument("--out", default=str(RESULTS_DIR / PROFILE["name"] / "external_dappscan"))
    a = ap.parse_args()
    out_root = Path(a.out)

    texts, labels, groups, sources, names = load_records()
    d_texts, d_labels, d_groups, d_names = load_dappscan()
    n_bench = len(texts)
    texts, labels = list(texts) + d_texts, list(labels) + d_labels
    groups, sources = list(groups) + d_groups, list(sources) + ["dappscan"] * len(d_texts)
    set_groups(groups)
    src = np.asarray(sources, dtype=object)
    test_idx = np.arange(n_bench, len(texts))
    print(f"[EXT] DAppSCAN test set: {len(d_texts)} contracts, {len(set(d_groups))} groups; "
          f"benchmark: {n_bench} contracts (profile {PROFILE['name']})")
    (out_root).mkdir(parents=True, exist_ok=True)
    (out_root / "test_contracts.json").write_text(json.dumps(
        {"test_idx_offset": n_bench, "contract_identifier": d_names}, indent=1), encoding="utf-8")

    summary_path = out_root / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for seed in a.seeds:
        for tset in a.train_sets:
            if tset == "dappscan_cv":
                local = get_cv_splits(d_labels, d_groups, seed=seed)
                splits = [(test_idx[tr], test_idx[te]) for tr, te in local]
                direction = "dappscan_cv"
                print(f"\n[EXT] seed {seed}  {direction}  ({len(splits)} folds within DAppSCAN)", flush=True)
            else:
                train_idx = np.where(np.isin(src, TRAIN_SETS[tset]))[0]
                splits = [(train_idx, test_idx)]
                direction = f"{tset}_to_dappscan"
                print(f"\n[EXT] seed {seed}  {direction}  (train {len(train_idx)}, test {len(test_idx)})",
                      flush=True)
            for name in a.models:
                run_dir = out_root / f"seed_{seed}" / direction
                done = run_dir / name / "fold_results.json"
                if done.exists():
                    f1 = json.loads(done.read_text())["aggregate"]["macro_f1_mean"]
                else:
                    set_seed(seed)
                    set_results_dir(run_dir)
                    try:
                        f1 = _run(name, texts, labels, sources, splits)["aggregate"]["macro_f1_mean"]
                    except (StopRequested, KeyboardInterrupt) as e:
                        print(f"[STOPPED] {e or 'Ctrl+C'} -- rerun to resume.", flush=True)
                        raise SystemExit(3)
                    except Exception as e:                      # noqa: BLE001 -- logged, run continues
                        print(f"  {name} FAILED: {type(e).__name__}: {e}", flush=True)
                        continue
                print(f"  {name:<16} DAppSCAN macro-F1 = {f1:.4f}", flush=True)
                summary.setdefault(name, {}).setdefault(direction, {})[str(seed)] = f1
                summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[OK] summary -> {summary_path}")


if __name__ == "__main__":
    main()
