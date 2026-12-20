"""
external_report.py
------------------
Report for the DAppSCAN external test (external_eval.py). Reads saved predictions
only; nothing is trained.

For every model and training setting (benchmark / SolidiFI / real-world -> DAppSCAN,
and 5-fold CV within DAppSCAN as a reference): macro-F1 and accuracy pooled over the
seeds, with a 95% bootstrap interval that resamples DAppSCAN groups (same project or
near-copies, see build_dappscan_testset.py). Also:
  - the same on stricter subsets: without files that share >= half of their 5-grams
    with one benchmark contract, without access-control labels that rest on SWC-108
    alone, and only files declaring Solidity >= 0.5;
  - per-class recall of the benchmark-trained models;
  - paired differences SmartBERT / CodeBERT minus TF-IDF+LR and SmartBERT minus
    CodeBERT (same resampled groups);
  - two trivial references: always predicting the largest class, and the expected
    macro-F1 of guessing classes in proportion to the test labels.

    UB_PROFILE=main python external_report.py [--root results/main/external_dappscan]

Outputs: <root>/report.txt and <root>/report.json
"""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("UB_PROFILE", "main")
from analyze_results import macro_f1, macro_f1_from_cm, cm_of, MODEL_NAME  # noqa: E402
from train.config import DATA_DIR, LABELS, LABEL2IDX, RESULTS_DIR, PROFILE  # noqa: E402

K = len(LABELS)
MODELS = ["smartbert", "codebert", "xgboost", "gnn", "smartembed", "hybridvuldetect", "deepsolid", "eth2vec",
          "tfidf_lr", "static_xgb"]
SHORT = {**{m: MODEL_NAME[m].split(" (")[0] for m in MODEL_NAME},
         "tfidf_lr": "TF-IDF+LR (ctrl)", "static_xgb": "static XGB (ctrl)"}
DIRECTIONS = ["benchmark_to_dappscan", "realworld_to_dappscan", "solidifi_to_dappscan", "dappscan_cv"]
DIR_SHORT = {"benchmark_to_dappscan": "benchmark", "realworld_to_dappscan": "real-world",
             "solidifi_to_dappscan": "SolidiFI", "dappscan_cv": "DAppSCAN CV"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(RESULTS_DIR / PROFILE["name"] / "external_dappscan"))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    root = Path(a.root)
    meta = json.loads((root / "test_contracts.json").read_text(encoding="utf-8"))
    off, ids = meta["test_idx_offset"], meta["contract_identifier"]
    man = {r["contract_identifier"]: r for r in csv.DictReader(
        (DATA_DIR / "external_dappscan" / "manifest.csv").open(encoding="utf-8"))}
    rows = [man[i] for i in ids]
    n = len(rows)
    y = np.array([LABEL2IDX[r["category"]] for r in rows])
    grp = np.array([r["group_identifier"] for r in rows], dtype=object)
    subsets = {
        "all": np.ones(n, bool),
        "no near-copy": np.array([float(r["max_containment_benchmark"]) < 0.5 for r in rows]),
        "no SWC-108-only": np.array([r["interpretive"] == "0" for r in rows]),
        "declared >=0.5": np.array([r["era_declared"] == ">=0.5" for r in rows]),
    }
    subsets["both exclusions"] = subsets["no near-copy"] & subsets["no SWC-108-only"]

    # group bootstrap weights
    rng = np.random.default_rng(0)
    g_ids, inv = np.unique(grp, return_inverse=True)
    W = rng.multinomial(len(g_ids), np.full(len(g_ids), 1 / len(g_ids)), size=a.n_boot)[:, inv].astype(float)

    # predictions: preds[direction][model] = list over seeds of length-n vectors
    preds, seeds_seen, eligible = {}, {}, {}
    for d in DIRECTIONS:
        for m in MODELS:
            plist, sl, el = [], [], []
            for sd in sorted(root.glob("seed_*")):
                f = sd / d / m / "fold_results.json"
                if not f.exists():
                    continue
                p = np.full(n, -1, dtype=int)
                e = np.ones(n, bool)
                for fold in json.loads(f.read_text(encoding="utf-8"))["folds"]:
                    idx = np.asarray(fold["test_idx"], dtype=int) - off
                    assert np.array_equal(y[idx], np.asarray(fold["y_true"])), f"{f}: labels do not match"
                    p[idx] = fold["y_pred"]
                    if "test_eligible" in fold:
                        e[idx] = fold["test_eligible"]
                assert (p >= 0).all(), f"{f}: not every test contract predicted"
                plist.append(p)
                el.append(e)
                sl.append(int(sd.name.split("_")[1]))
            if plist:
                preds.setdefault(d, {})[m] = plist
                seeds_seen[(d, m)] = sl
                eligible[(d, m)] = el

    L, R = [], {"n": n, "groups": int(len(g_ids)), "class_counts": {LABELS[c]: int((y == c).sum()) for c in range(K)}}
    say = L.append
    say(f"DAppSCAN external test: {n} contracts, {len(g_ids)} groups; classes "
        + ", ".join(f"{LABELS[c]} {int((y == c).sum())}" for c in range(K)))
    say("Subsets: no near-copy = without files sharing >= 50% of their 5-grams with one benchmark contract; "
        "no SWC-108-only = without access-control labels resting on SWC-108 alone; both exclusions = both")
    say("Sizes: " + ", ".join(f"{k} n={int(v.sum())}" for k, v in subsets.items()))
    big = np.bincount(y, minlength=K).argmax()
    share = np.bincount(y, minlength=K) / n
    say(f"References: always '{LABELS[big]}' macro-F1 {macro_f1(y, np.full(n, big)):.3f} (accuracy {share[big]:.3f}); "
        f"guessing in proportion to the labels: expected macro-F1 {share.mean():.3f} "
        f"(accuracy {float((share ** 2).sum()):.3f})")
    say("")

    def stats_for(plist, sel):
        yt = np.concatenate([y[sel]] * len(plist))
        yp = np.concatenate([p[sel] for p in plist])
        mf = macro_f1(yt, yp)
        acc = float((yt == yp).mean())
        boots = [float(macro_f1_from_cm(sum(cm_of(y[sel], p[sel], W[b][sel]) for p in plist)))
                 for b in range(a.n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"macro_f1": mf, "acc": acc, "ci": [float(lo), float(hi)], "boot": boots}

    say("1. MACRO-F1 ON DAppSCAN by training set (pooled over seeds; 95% group bootstrap; accuracy in brackets)")
    say(f"  {'model':<20}" + "".join(f"{DIR_SHORT[d]:>30}" for d in DIRECTIONS))
    res = {}
    for m in MODELS:
        cells = []
        for d in DIRECTIONS:
            if m not in preds.get(d, {}):
                cells.append(f"{'-':>30}")
                continue
            s = stats_for(preds[d][m], subsets["all"])
            res.setdefault(d, {})[m] = {k: v for k, v in s.items() if k != "boot"} | {"seeds": seeds_seen[(d, m)]}
            res[d][m]["_boot"] = s["boot"]
            cells.append(f"{s['macro_f1']:.3f} [{s['ci'][0]:.2f},{s['ci'][1]:.2f}] ({s['acc']:.2f})".rjust(30))
        say(f"  {SHORT[m]:<20}" + "".join(cells))
    say("  seeds: " + "; ".join(f"{DIR_SHORT[dd]} {sorted({len(v) for (d2, _), v in seeds_seen.items() if d2 == dd})}"
                               for dd in DIRECTIONS if dd in preds))
    say("")

    say("2. BENCHMARK-TRAINED MODELS ON STRICTER SUBSETS (macro-F1, pooled over seeds)")
    d = "benchmark_to_dappscan"
    say(f"  {'model':<20}" + "".join(f"{k + ' (' + str(int(v.sum())) + ')':>22}" for k, v in subsets.items()))
    sub_res = {}
    for m in MODELS:
        if m not in preds.get(d, {}):
            continue
        vals = {k: macro_f1(np.concatenate([y[v]] * len(preds[d][m])), np.concatenate([p[v] for p in preds[d][m]]))
                for k, v in subsets.items()}
        sub_res[m] = vals
        say(f"  {SHORT[m]:<20}" + "".join(f"{vals[k]:>22.3f}" for k in subsets))
    R["subsets"] = sub_res
    say("")

    say("3. BENCHMARK-TRAINED MODELS: per-class recall on DAppSCAN (pooled over seeds) and predicted-class shares")
    say(f"  {'model':<20}" + "".join(f"{LABELS[c][:12]:>14}" for c in range(K)) + "   most predicted")
    pc = {}
    for m in MODELS:
        if m not in preds.get(d, {}):
            continue
        yt = np.concatenate([y] * len(preds[d][m]))
        yp = np.concatenate(preds[d][m])
        rec = [float((yp[yt == c] == c).mean()) for c in range(K)]
        top = Counter(yp.tolist()).most_common(1)[0]
        pc[m] = {"recall": dict(zip(LABELS, rec)), "most_predicted": [LABELS[top[0]], top[1] / len(yp)]}
        say(f"  {SHORT[m]:<20}" + "".join(f"{r:>14.2f}" for r in rec) + f"   {LABELS[top[0]]} {top[1] / len(yp):.0%}")
    R["per_class"] = pc
    say("")

    say("4. PAIRED DIFFERENCES on DAppSCAN (macro-F1, same resampled groups; 95% interval)")
    pairs = [("smartbert", "tfidf_lr"), ("codebert", "tfidf_lr"), ("smartbert", "codebert")]
    pr = {}
    for dd in ("benchmark_to_dappscan", "realworld_to_dappscan", "dappscan_cv"):
        for ma, mb in pairs:
            if ma in res.get(dd, {}) and mb in res.get(dd, {}):
                diff = res[dd][ma]["macro_f1"] - res[dd][mb]["macro_f1"]
                bd = np.array(res[dd][ma]["_boot"]) - np.array(res[dd][mb]["_boot"])
                lo, hi = np.percentile(bd, [2.5, 97.5])
                p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
                pr[f"{dd}:{ma}-{mb}"] = {"diff": diff, "ci": [float(lo), float(hi)], "p": p}
                ps = "p<0.001" if p == 0 else f"p={p:.3f}"
                say(f"  {DIR_SHORT[dd]:<12} {SHORT[ma] + ' - ' + SHORT[mb]:<38} {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  {ps}")
    R["paired"] = pr
    say("")

    # chance level of each model: macro-F1 when the test labels are shuffled, which keeps
    # both the label mix and the model's own prediction mix
    say("5. CHANCE LEVEL PER MODEL: mean macro-F1 over 2000 label shufflings (same shuffle for every seed);")
    say("   'above' = the lower end of the 95% group-bootstrap interval of section 1 exceeds it")
    say(f"  {'model':<20}" + "".join(f"{DIR_SHORT[dd]:>24}" for dd in DIRECTIONS))
    rng2 = np.random.default_rng(1)
    perms = [rng2.permutation(n) for _ in range(2000)]
    ch = {}
    for m in MODELS:
        cells = []
        for dd in DIRECTIONS:
            if m not in preds.get(dd, {}):
                cells.append(f"{'-':>24}")
                continue
            plist = preds[dd][m]
            null = np.mean([macro_f1_from_cm(sum(cm_of(y[pi], p) for p in plist)) for pi in perms])
            obs = res[dd][m]
            above = obs["ci"][0] > null
            ch.setdefault(dd, {})[m] = {"chance": float(null), "observed": obs["macro_f1"], "above": bool(above)}
            cells.append(f"{obs['macro_f1']:.3f} vs {null:.3f} {'above' if above else '  -  '}".rjust(24))
        say(f"  {SHORT[m]:<20}" + "".join(cells))
    R["chance"] = ch
    say("")

    # ETH2Vec scores non-compiling test files with the majority training class; report the compiled ones too
    d = "benchmark_to_dappscan"
    if "eth2vec" in preds.get(d, {}):
        el = eligible[(d, "eth2vec")]
        ok = el[0]
        assert all(np.array_equal(ok, e) for e in el), "compiled set differs between seeds"
        plist = preds[d]["eth2vec"]
        mf_ok = macro_f1(np.concatenate([y[ok]] * len(plist)), np.concatenate([p[ok] for p in plist]))
        acc_ok = float(np.mean(np.concatenate([p[ok] == y[ok] for p in plist])))
        say(f"ETH2Vec: {int(ok.sum())} of {n} DAppSCAN files compile on their own ({n - int(ok.sum())} get the majority "
            f"training class); benchmark-trained macro-F1 on the compiled ones {mf_ok:.3f} (accuracy {acc_ok:.3f}); "
            f"their classes: " + ", ".join(f"{LABELS[c]} {int((y[ok] == c).sum())}" for c in range(K)))
        R["eth2vec_compiled"] = {"n": int(ok.sum()), "macro_f1": mf_ok, "acc": acc_ok}

    for d in res:
        for m in res[d]:
            res[d][m].pop("_boot", None)
    R["by_training_set"] = res
    (root / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (root / "report.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
