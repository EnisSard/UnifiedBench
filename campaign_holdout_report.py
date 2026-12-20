"""
campaign_holdout_report.py
--------------------------
Report for campaign_holdout_eval.py (saved predictions only, no training).

For every held-out CGT campaign: its size and class mix, and per model the score on
its contracts when the campaign is held out (mean over the hold-out seeds) next to
the score on the SAME contracts in the main run (out-of-fold, repeats with the same
seeds), where the campaign's other contracts are in training. Score: accuracy for
campaigns whose contracts all carry one class (macro-F1 over one true class is not
meaningful there), macro-F1 otherwise; both are written to the JSON.

    UB_PROFILE=main python campaign_holdout_report.py [--run results/main]

Writes <run>/campaign_holdout/holdout_report.txt and holdout_report.json.
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("UB_PROFILE", "main")
from analyze_results import Data, load_run_dir, oof_predictions, macro_f1, MODEL_NAME  # noqa: E402
from train.config import LABELS, RESULTS_DIR  # noqa: E402

MODELS = ["smartbert", "codebert", "tfidf_lr", "xgboost", "static_xgb", "gnn", "smartembed", "hybridvuldetect",
          "deepsolid", "eth2vec"]
SHORT = {**{m: MODEL_NAME[m].split(" (")[0] for m in MODEL_NAME}, "tfidf_lr": "TF-IDF+LR", "static_xgb": "Static XGB"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RESULTS_DIR / "main"))
    run = Path(ap.parse_args().run)
    root = run / "campaign_holdout"
    data = Data()
    seeds = sorted(int(d.name.split("_")[1]) for d in root.glob("seed_*"))
    campaigns = sorted({c.name for s in seeds for c in (root / f"seed_{s}").iterdir() if c.is_dir()},
                       key=lambda c: -len(json.loads(next((root / f"seed_{seeds[0]}" / c).glob("*/fold_results.json"))
                                                     .read_text(encoding="utf-8"))["folds"][0]["test_idx"]))
    # main-run out-of-fold predictions on the same seeds
    import analyze_results as ar
    ar.MODEL_ORDER[:] = list(dict.fromkeys(ar.MODEL_ORDER + MODELS))
    reps = load_run_dir(run / "repeats")
    oof = {m: [oof_predictions(reps[s][m], data)[0] for s in seeds] for m in MODELS}

    L, R = [], {"seeds": seeds, "campaigns": {}}
    say = L.append
    say(f"Campaign hold-out (seeds {seeds}): score on the held-out campaign vs the same contracts in the main run")
    say("score = accuracy for single-class campaigns, macro-F1 otherwise; 'in CV' = main-run out-of-fold, same seeds")
    say("")
    hdr = f"  {'campaign':<15}{'n':>5}  {'classes (share of main class)':<38}{'score':>9}" + \
          "".join(f"{SHORT[m][:10]:>12}" for m in MODELS) + f"{'mean':>8}"
    say(hdr)
    for c in campaigns:
        idx = None
        held = {}
        for m in MODELS:
            accs, f1s, preds = [], [], []
            for s in seeds:
                f = root / f"seed_{s}" / c / m / "fold_results.json"
                fold = json.loads(f.read_text(encoding="utf-8"))["folds"][0]
                ti = np.asarray(fold["test_idx"])
                assert idx is None or np.array_equal(idx, ti)
                idx = ti
                yt, yp = np.asarray(fold["y_true"]), np.asarray(fold["y_pred"])
                assert np.array_equal(yt, data.y[ti])
                accs.append(float((yt == yp).mean()))
                f1s.append(macro_f1(yt, yp))
                preds.append(yp)
            cv_acc = float(np.mean([(p[idx] == data.y[idx]).mean() for p in oof[m]]))
            cv_f1 = float(np.mean([macro_f1(data.y[idx], p[idx]) for p in oof[m]]))
            most = Counter(np.concatenate(preds).tolist()).most_common(1)[0]
            held[m] = {"acc": float(np.mean(accs)), "macro_f1": float(np.mean(f1s)), "cv_acc": cv_acc,
                       "cv_macro_f1": cv_f1, "most_predicted": [LABELS[most[0]], most[1] / (len(idx) * len(seeds))]}
        cnt = Counter(data.y[idx].tolist())
        single = len(cnt) == 1
        key = "acc" if single else "macro_f1"
        main_cls, main_n = cnt.most_common(1)[0]
        mix = ", ".join(f"{LABELS[k][:6]} {v}" for k, v in cnt.most_common()) + f" ({main_n / len(idx):.0%})"
        R["campaigns"][c] = {"n": int(len(idx)), "classes": {LABELS[k]: int(v) for k, v in cnt.items()},
                             "score": "accuracy" if single else "macro_f1", "models": held}
        cvs = [held[m]["cv_" + key] for m in MODELS]
        hos = [held[m][key] for m in MODELS]
        say(f"  {c:<15}{len(idx):>5}  {mix[:38]:<38}{'in CV':>9}" + "".join(f"{v:>12.2f}" for v in cvs)
            + f"{np.mean(cvs):>8.2f}")
        say(f"  {'':<15}{'':>5}  {'':<38}{'held out':>9}" + "".join(f"{v:>12.2f}" for v in hos)
            + f"{np.mean(hos):>8.2f}")
        R["campaigns"][c]["mean_over_models"] = {"in_cv": float(np.mean(cvs)), "held_out": float(np.mean(hos)),
                                                 "acc_in_cv": float(np.mean([held[m]["cv_acc"] for m in MODELS])),
                                                 "acc_held_out": float(np.mean([held[m]["acc"] for m in MODELS]))}
    say("")
    say("  Mean over the campaigns (same score per campaign), in CV -> held out:")
    R["mean_over_campaigns"] = {}
    for m in MODELS:
        key = lambda c: "acc" if R["campaigns"][c]["score"] == "accuracy" else "macro_f1"
        cv = np.mean([R["campaigns"][c]["models"][m]["cv_" + key(c)] for c in campaigns])
        ho = np.mean([R["campaigns"][c]["models"][m][key(c)] for c in campaigns])
        R["mean_over_campaigns"][m] = {"in_cv": float(cv), "held_out": float(ho)}
        say(f"    {SHORT[m]:<16}{cv:.2f} -> {ho:.2f}  ({ho - cv:+.2f})")
    say("")
    say("  Accuracy, mean over the models, in CV -> held out:")
    for c in campaigns:
        mm = R["campaigns"][c]["mean_over_models"]
        say(f"    {c:<15}{mm['acc_in_cv']:.2f} -> {mm['acc_held_out']:.2f}")
    (root / "holdout_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (root / "holdout_report.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
