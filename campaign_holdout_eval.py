"""
campaign_holdout_eval.py
------------------------
Leave-one-campaign-out evaluation on the CGT part of the benchmark.

For every held-out CGT campaign C (the tool evaluation that assessed and labelled
the contracts), the test set is every CGT contract that C labelled, and the
training set is every other contract of the benchmark whose clone family contains
no test contract. No contract labelled by C, and no clone of one, is seen in
training, so the score measures transfer to a campaign with its own contract
selection and labelling criteria. Comparing it with the same contracts' out-of-fold
score under the main protocol (where other contracts of C are in training) shows
how much of a model's CGT performance depends on having seen the campaign.

    UB_PROFILE=main python campaign_holdout_eval.py                 # seeds 42-44
    UB_PROFILE=main python campaign_holdout_eval.py --min-size 20 --seeds 42

Outputs:
    results/<profile>/campaign_holdout/seed_<s>/<campaign>/<model>/fold_results.json
    results/<profile>/campaign_holdout/holdout_summary.json

Resumable like run_all.py (finished (seed, campaign, model) runs are skipped; the
STOP file stops cleanly between folds). Run with PYTHONHASHSEED=0.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from train.config import MANIFEST, PROFILE, RESULTS_DIR, set_seed, set_results_dir, set_groups, StopRequested
from train.data_loader import load_records

MODELS = ["xgboost", "smartembed", "eth2vec", "deepsolid", "hybridvuldetect", "gnn", "smartbert", "codebert",
          "tfidf_lr", "static_xgb"]


def campaigns_by_file():
    """contract_identifier -> set of CGT campaigns that labelled it (empty for SmartBugs)."""
    out = {}
    with MANIFEST.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ds = r["original_dataset"]
            out[r["contract_identifier"]] = (set(ds[len("CGT ("):-1].split("+"))
                                             if ds.startswith("CGT (") else set())
    return out


def main():
    from run_all import _run_fn
    ap = argparse.ArgumentParser(description="Leave-one-campaign-out evaluation (CGT campaigns).")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--min-size", type=int, default=20,
                    help="hold out every campaign that labelled at least this many benchmark contracts")
    ap.add_argument("--campaigns", nargs="+", help="explicit campaigns (overrides --min-size)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the held-out splits and exit (no training)")
    a = ap.parse_args()
    out_root = Path(a.out) if a.out else RESULTS_DIR / PROFILE["name"] / "campaign_holdout"

    texts, labels, group_ids, source_datasets, filenames = load_records()
    set_groups(group_ids)
    camp = campaigns_by_file()
    file_camps = [camp.get(n, set()) for n in filenames]
    sizes = Counter(c for cs in file_camps for c in cs)
    held = a.campaigns or sorted([c for c, n in sizes.items() if n >= a.min_size], key=lambda c: -sizes[c])
    groups = np.asarray(group_ids, dtype=object)
    y = np.asarray(labels)
    print(f"[HOLDOUT] campaigns: " + ", ".join(f"{c} ({sizes[c]})" for c in held))

    summary_path = out_root / "holdout_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for seed in a.seeds:
        for c in held:
            test = np.array([i for i, cs in enumerate(file_camps) if c in cs], dtype=int)
            test_groups = set(groups[test])
            train = np.array([i for i in range(len(texts)) if groups[i] not in test_groups], dtype=int)
            dropped = len(texts) - len(train) - len(test)
            print(f"\n[HOLDOUT] seed {seed}  campaign {c}: test {len(test)} "
                  f"({dict(Counter(y[test].tolist()))}), train {len(train)}, "
                  f"clone-family members dropped from training {dropped}")
            run_dir = out_root / f"seed_{seed}" / c
            if a.dry_run:
                continue
            for name in a.models:
                done = run_dir / name / "fold_results.json"
                if done.exists() and not a.overwrite:
                    fold = json.loads(done.read_text())["folds"][0]
                else:
                    set_seed(seed)
                    set_results_dir(run_dir)
                    try:
                        fold = _run_fn(name)(texts, labels, source_datasets, [(train, test)])["folds"][0]
                    except (StopRequested, KeyboardInterrupt) as e:
                        print(f"[STOPPED] {e or 'Ctrl+C'} -- rerun to resume.", flush=True)
                        raise SystemExit(3)
                    except Exception as e:
                        print(f"  {name} failed: {e}")
                        continue
                yt, yp = np.asarray(fold["y_true"]), np.asarray(fold["y_pred"])
                acc = float((yt == yp).mean())
                print(f"  {name:<16} accuracy = {acc:.3f}  macro-F1 = {fold['macro_f1']:.3f}")
                summary.setdefault(name, {}).setdefault(c, {})[str(seed)] = {
                    "accuracy": acc, "macro_f1": fold["macro_f1"], "n_test": int(len(test)),
                    "n_train": int(len(train)), "dropped_clone_members": int(dropped)}
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(json.dumps(summary, indent=2))
    if a.dry_run:
        print("\n[DRY RUN] no model was trained.")
        return
    print(f"\n[OK] summary -> {summary_path}")


if __name__ == "__main__":
    main()
