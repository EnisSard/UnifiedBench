"""
fold_convention_check.py
------------------------
Fold-level real-world macro-F1 under explicit class-set conventions, and the
per-repeat comparisons reported descriptively. Reads saved out-of-fold
predictions only; nothing is trained.

    UB_PROFILE=main python fold_convention_check.py [--run results/main]

Why: the real-world part of a test fold can lack a class (e.g. no real-world
Front-Running contract in a fold), and macro-F1 depends on which classes are
averaged. The pipeline uses scikit-learn's default (average over the classes in
y_true OR y_pred, zero_division=0). This script recomputes the fold-level
real-world tests under three conventions:

  union   default: classes present in the fold's true or predicted labels
  fixed6  all six classes, zero_division=0 (an absent, unpredicted class scores 0)
  truth   only the classes present in the fold's true labels (predictions of an
          absent class still count as errors for the true class)

and reports, for SmartBERT against every other model, the mean fold difference
and the Holm-adjusted corrected resampled t-test (Nadeau-Bengio) with the mean
and the largest test/train ratio. It also writes the per-repeat comparisons
(overall fold-mean and pooled real-world macro-F1) as differences and win counts
without significance tests, because all repeats re-split the same contracts.

Outputs: <run>/analysis/fold_conventions.txt and fold_conventions.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

os.environ.setdefault("UB_PROFILE", "main")
from analyze_results import (Data, load_run_dir, oof_predictions, macro_f1, corrected_t,  # noqa: E402
                             holm, fmt_p, MODEL_ORDER, MODEL_NAME, K)

ROOT = Path(__file__).parent.resolve()
CONVENTIONS = ("union", "fixed6", "truth")


def rw_f1(yt, yp, convention):
    yt, yp = np.asarray(yt), np.asarray(yp)
    if convention == "union":
        return float(f1_score(yt, yp, average="macro", zero_division=0))
    if convention == "fixed6":
        return float(f1_score(yt, yp, labels=list(range(K)), average="macro", zero_division=0))
    if convention == "truth":
        return float(f1_score(yt, yp, labels=sorted(set(yt.tolist())), average="macro", zero_division=0))
    raise ValueError(convention)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results" / "main"))
    ap.add_argument("--ref", default="smartbert")
    a = ap.parse_args()
    run = Path(a.run)
    repeats = load_run_dir(run / "repeats")
    seeds = sorted(repeats)
    models = [m for m in MODEL_ORDER if all(m in repeats[s] for s in seeds)]
    ref = a.ref
    lines = []
    say = lines.append

    # fold composition
    ref_folds = [f for s in seeds for f in repeats[s][ref]["folds"]]
    n_missing_all, n_missing_rw, missing_rw = 0, 0, {}
    for f in ref_folds:
        yt, src = np.asarray(f["y_true"]), np.asarray(f["sources"])
        n_missing_all += len(set(range(K)) - set(yt.tolist())) > 0
        absent = sorted(set(range(K)) - set(yt[src == "realworld"].tolist()))
        if absent:
            n_missing_rw += 1
            for c in absent:
                missing_rw[c] = missing_rw.get(c, 0) + 1
    ratios = np.array([f["n_test"] / f["n_train"] for f in ref_folds])
    say(f"Run: {run}  seeds {seeds}  folds {len(ref_folds)}")
    say(f"Folds missing a class among ALL test contracts: {n_missing_all} of {len(ref_folds)}")
    say(f"Folds whose REAL-WORLD part misses at least one class: {n_missing_rw} of {len(ref_folds)}; "
        f"missing per class: {{{', '.join(f'{c}: {n}' for c, n in sorted(missing_rw.items()))}}}")
    say(f"test/train ratio: mean {ratios.mean():.3f}, max {ratios.max():.3f}")
    say("")

    # fold-level real-world F1 per convention
    fold_rw = {cv: {} for cv in CONVENTIONS}
    check = []
    for m in models:
        for cv in CONVENTIONS:
            vals = []
            for s in seeds:
                for f in repeats[s][m]["folds"]:
                    yt, yp, src = (np.asarray(f[k]) for k in ("y_true", "y_pred", "sources"))
                    mk = src == "realworld"
                    vals.append(rw_f1(yt[mk], yp[mk], cv))
            fold_rw[cv][m] = np.array(vals)
        stored = np.array([f["realworld_macro_f1"] for s in seeds for f in repeats[s][m]["folds"]])
        check.append(float(np.max(np.abs(stored - fold_rw["union"][m]))))
    say(f"Check: 'union' reproduces the stored per-fold real-world macro-F1 (max abs diff {max(check):.2e})")
    say("")

    out = {"seeds": seeds, "n_folds": len(ref_folds), "folds_missing_rw_class": n_missing_rw,
           "missing_rw_per_class": missing_rw, "ratio_mean": float(ratios.mean()),
           "ratio_max": float(ratios.max()), "conventions": {}}
    others = [m for m in models if m != ref]
    say(f"Fold-level REAL-WORLD macro-F1: {MODEL_NAME[ref]} minus each model; corrected resampled t, "
        f"Holm over the {len(others)} comparisons with {MODEL_NAME[ref]}")
    for cv in CONVENTIONS:
        res = {}
        for label, ratio in (("mean", ratios.mean()), ("max", ratios.max())):
            raw = {m: corrected_t(fold_rw[cv][ref] - fold_rw[cv][m], ratio)[4] for m in others}
            adj = holm(raw)
            res[label] = adj
        means = {m: float(np.mean(fold_rw[cv][m])) for m in models}
        diffs = {m: float(np.mean(fold_rw[cv][ref] - fold_rw[cv][m])) for m in others}
        out["conventions"][cv] = {"model_mean": means, "diff": diffs, "p_holm_mean_ratio": res["mean"],
                                  "p_holm_max_ratio": res["max"]}
        say(f"  convention = {cv}")
        say(f"    {'vs':<18}{'mean F1 (model)':>16}{'diff':>9}{'p_holm (mean)':>15}{'p_holm (max)':>14}")
        for m in others:
            say(f"    {MODEL_NAME[m]:<18}{means[m]:>16.3f}{diffs[m]:>+9.3f}{fmt_p(res['mean'][m]):>15}"
                f"{fmt_p(res['max'][m]):>14}")
        say(f"    ({MODEL_NAME[ref]} mean fold real-world F1: {means[ref]:.3f})")
    say("")

    # descriptive per-repeat comparisons (no tests)
    data = Data()
    rw = data.masks["realworld"]
    pooled = {m: np.array([macro_f1(data.y[rw], oof_predictions(repeats[s][m], data)[0][rw]) for s in seeds])
              for m in models}
    rep = {m: np.array([np.mean([f["macro_f1"] for f in repeats[s][m]["folds"]]) for s in seeds]) for m in models}
    say(f"Per-repeat comparisons ({len(seeds)} repeats; descriptive, no test: repeats re-split the same contracts)")
    say(f"  {'vs':<18}{'overall fold-mean: diff [min,max]':>36}{'wins':>7}{'pooled real-world: diff [min,max]':>38}{'wins':>7}")
    desc = {}
    for m in others:
        d_r, d_p = rep[ref] - rep[m], pooled[ref] - pooled[m]
        desc[m] = {"overall_mean": float(d_r.mean()), "overall_min": float(d_r.min()), "overall_max": float(d_r.max()),
                   "overall_wins": int((d_r > 0).sum()), "pooled_rw_mean": float(d_p.mean()),
                   "pooled_rw_min": float(d_p.min()), "pooled_rw_max": float(d_p.max()),
                   "pooled_rw_wins": int((d_p > 0).sum())}
        e = desc[m]
        ov = "{:+.3f} [{:+.3f}, {:+.3f}]".format(e["overall_mean"], e["overall_min"], e["overall_max"])
        pr = "{:+.3f} [{:+.3f}, {:+.3f}]".format(e["pooled_rw_mean"], e["pooled_rw_min"], e["pooled_rw_max"])
        say(f"  {MODEL_NAME[m]:<18}{ov:>36}{e['overall_wins']:>4}/{len(seeds)}"
            f"{pr:>38}{e['pooled_rw_wins']:>4}/{len(seeds)}")
    out["per_repeat"] = desc

    adir = run / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    (adir / "fold_conventions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (adir / "fold_conventions.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
