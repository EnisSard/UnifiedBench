"""
compiler_era_check.py
---------------------
Results by Solidity compiler era (source, campaign and compiler
era are confounded). Reads saved predictions only; nothing is trained.

Era of a contract, two ways:
  declared  the first version number in its `pragma solidity` statement:
            '<=0.4', '>=0.5', or 'none' (no pragma). Read from the dataset file with
            the same function that fills the manifest column solidity_pragma.
  syntax    'pre-0.5' if the source (comments and string contents removed) uses a
            construct that Solidity 0.5 removed: throw, sha3(), suicide(), var
            declarations, constant functions, msg.gas, block.blockhash, callcode,
            the time unit 'years'; otherwise '0.5-compatible'. This also places
            contracts without a pragma.

Sections
  1. Composition: contracts per source and era, class mix, pre-0.5 constructs.
  2. Main run, repeats pooled: real-world accuracy and macro-F1 per model by era,
     with 95% clone-group bootstrap intervals. Because the eras differ in class mix,
     a class-standardised accuracy is also given: per-class recall in the era,
     weighted by the class shares of all real-world contracts (classes absent from
     the era are left out and the weights renormalised).
  3. Source hold-out (SolidiFI -> real-world): the same by era of the real-world
     test contracts, pooled over the hold-out seeds. SolidiFI's own era is shown in
     section 1.

    UB_PROFILE=main python compiler_era_check.py [--run results/main]

Outputs: <run>/analysis/compiler_era.txt and compiler_era.json
"""
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("UB_PROFILE", "main")
from analyze_results import (Data, load_run_dir, oof_predictions, macro_f1, macro_f1_from_cm,  # noqa: E402
                             cm_of, bootstrap_weights, MODEL_ORDER, MODEL_NAME, K)
from build_unified_dataset import declared_pragma, strip_comments, _STRING_LITERAL  # noqa: E402
from train.config import EXPANDED_DIR, SYNTHETIC_DIR, LABELS  # noqa: E402
from train.data_loader import load_records  # noqa: E402

ROOT = Path(__file__).parent.resolve()
CONTROLS = {"tfidf_lr": "TF-IDF+LR (control)", "static_xgb": "static XGB (control)"}
SHORT = {**{m: MODEL_NAME[m].split(" (")[0] for m in MODEL_ORDER}, **CONTROLS}
DECLARED = ("<=0.4", ">=0.5", "none")
SYNTAX = ("pre-0.5", "0.5-compatible")

# constructs removed in Solidity 0.5.0 (applied to code without comments and string contents)
PRE05 = {
    "throw": re.compile(r"\bthrow\b"),
    "sha3": re.compile(r"\bsha3\s*\("),
    "suicide": re.compile(r"\bsuicide\s*\("),
    "var": re.compile(r"\bvar\s+[A-Za-z_$(]"),
    "constant function": re.compile(r"\bfunction\b[^{;]*\)[^{;]*\bconstant\b"),
    "msg.gas": re.compile(r"\bmsg\s*\.\s*gas\b"),
    "block.blockhash": re.compile(r"\bblock\s*\.\s*blockhash\b"),
    "callcode": re.compile(r"\bcallcode\b"),
    "years": re.compile(r"\d\s*years\b"),
}


def declared_era(pragma: str) -> str:
    m = re.search(r"(\d+)\s*\.\s*(\d+)", pragma or "")
    if not m:
        return "none"
    return "<=0.4" if (int(m.group(1)), int(m.group(2))) <= (0, 4) else ">=0.5"


def pre05_constructs(code: str) -> list:
    body = _STRING_LITERAL.sub('""', strip_comments(code))
    return [k for k, rx in PRE05.items() if rx.search(body)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results" / "main"))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run = Path(a.run)
    shown = run.resolve().relative_to(ROOT).as_posix() if run.resolve().is_relative_to(ROOT) else run.name

    _, labels, _, sources, names = load_records()
    data = Data()
    y, sub = data.y, data.sub
    rw = data.masks["realworld"]

    # ── era of every contract ──
    decl, syn, constructs = [], [], []
    for n, lab, s in zip(names, labels, sources):
        code = ((SYNTHETIC_DIR if s == "solidifi" else EXPANDED_DIR) / LABELS[lab] / n).read_text(
            encoding="utf-8", errors="ignore")
        decl.append(declared_era(declared_pragma(code)))
        c = pre05_constructs(code)
        constructs.append(c)
        syn.append("pre-0.5" if c else "0.5-compatible")
    decl, syn = np.asarray(decl, dtype=object), np.asarray(syn, dtype=object)

    L = []
    say = L.append
    out = {"run": shown}
    say(f"Results by compiler era. Run: {shown}")
    say("declared = first version in the pragma; syntax = uses a construct removed in Solidity 0.5")
    say("")

    # ── 1. composition ──
    say("1. COMPOSITION")
    comp = {}
    for s in ("solidifi", "smartbugs", "cgt"):
        ms = sub == s
        comp[s] = {"n": int(ms.sum()),
                   "declared": {e: int((ms & (decl == e)).sum()) for e in DECLARED},
                   "syntax": {e: int((ms & (syn == e)).sum()) for e in SYNTAX}}
        say(f"  {s:<10} n={int(ms.sum()):>4}   declared: " +
            ", ".join(f"{e} {comp[s]['declared'][e]}" for e in DECLARED) +
            "   syntax: " + ", ".join(f"{e} {comp[s]['syntax'][e]}" for e in SYNTAX))
    cnt = Counter(k for i in np.flatnonzero(sub == "cgt") for k in constructs[i])
    say("  CGT contracts using each removed construct: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))
    out["composition"] = comp
    say("")
    say("  Real-world class mix by era (counts):")
    say(f"    {'era':<16}{'n':>5}  " + "  ".join(f"{LABELS[c][:10]:>10}" for c in range(K)))
    mix = {}
    for kind, arr, eras in (("declared", decl, DECLARED), ("syntax", syn, SYNTAX)):
        for e in eras:
            sel = rw & (arr == e)
            mix[f"{kind}:{e}"] = [int((sel & (y == c)).sum()) for c in range(K)]
            say(f"    {kind[:4] + ' ' + e:<16}{int(sel.sum()):>5}  " +
                "  ".join(f"{v:>10}" for v in mix[f"{kind}:{e}"]))
    out["class_mix"] = mix
    say("")

    # ── 2. main run ──
    repeats = load_run_dir(run / "repeats")
    seeds = sorted(repeats)
    for s in seeds:
        for m in CONTROLS:
            f = run / "repeats" / f"seed_{s}" / m / "fold_results.json"
            if f.exists():
                repeats[s][m] = json.loads(f.read_text(encoding="utf-8"))
    models = [m for m in MODEL_ORDER + list(CONTROLS) if all(m in repeats[s] for s in seeds)]
    preds = {m: [oof_predictions(repeats[s][m], data)[0] for s in seeds] for m in models}
    W = bootstrap_weights(data, a.n_boot, np.random.default_rng(0), strata=("realworld",))
    share = np.bincount(y[rw], minlength=K) / rw.sum()

    def std_acc(sel, plist):
        yt = np.concatenate([y[sel]] * len(plist))
        yp = np.concatenate([p[sel] for p in plist])
        present = [c for c in range(K) if (yt == c).any()]
        rec = {c: float((yp[yt == c] == c).mean()) for c in present}
        wsum = sum(share[c] for c in present)
        return sum(share[c] * rec[c] for c in present) / wsum

    def summarise(sel, plist, boot=True):
        yt = np.concatenate([y[sel]] * len(plist))
        yp = np.concatenate([p[sel] for p in plist])
        r = {"n": int(sel.sum()), "acc": float((yt == yp).mean()), "macro_f1": macro_f1(yt, yp),
             "std_acc": std_acc(sel, plist)}
        if boot and sel.sum():
            accs, f1s = [], []
            for b in range(a.n_boot):
                wb = W[b][sel]
                if wb.sum() == 0:
                    continue
                cm = sum(cm_of(y[sel], p[sel], wb) for p in plist)
                accs.append(np.trace(cm) / cm.sum())
                f1s.append(float(macro_f1_from_cm(cm)))
            r["acc_ci"] = [float(v) for v in np.percentile(accs, [2.5, 97.5])]
            r["macro_f1_ci"] = [float(v) for v in np.percentile(f1s, [2.5, 97.5])]
        return r

    say(f"2. MAIN RUN: real-world contracts by era, pooled over {len(seeds)} repeats "
        f"(95% clone-group bootstrap, {a.n_boot} resamples)")
    main_res = {}
    for kind, arr, eras in (("declared", decl, DECLARED), ("syntax", syn, SYNTAX)):
        say(f"  by {kind} era")
        say(f"    {'model':<22}" + "".join(f"{e + ' (n=' + str(int((rw & (arr == e)).sum())) + ')':>34}" for e in eras))
        say(f"    {'':<22}" + "".join(f"{'acc [95%]   macro-F1   std.acc':>34}" for _ in eras))
        for m in models:
            row = {}
            cells = []
            for e in eras:
                r = summarise(rw & (arr == e), preds[m])
                row[e] = r
                ci = r.get("acc_ci", [float("nan")] * 2)
                cells.append(f"{r['acc']:.3f} [{ci[0]:.2f},{ci[1]:.2f}]  {r['macro_f1']:.3f}  {r['std_acc']:.3f}")
            main_res.setdefault(kind, {})[m] = row
            say(f"    {SHORT[m]:<22}" + "".join(f"{c:>34}" for c in cells))
        say("")
    out["main"] = main_res

    # ── 3. source hold-out, SolidiFI -> real-world ──
    loso_root = run / "loso"
    loso = {}
    if loso_root.exists():
        lseeds = sorted(int(d.name.split("_")[1]) for d in loso_root.glob("seed_*"))
        lpreds = {}
        for m in models:
            plist = []
            for s in lseeds:
                f = loso_root / f"seed_{s}" / "solidifi_to_realworld" / m / "fold_results.json"
                if not f.exists():
                    continue
                fold = json.loads(f.read_text(encoding="utf-8"))["folds"][0]
                idx = np.asarray(fold["test_idx"], dtype=int)
                assert np.array_equal(y[idx], np.asarray(fold["y_true"])), "LOSO results do not match the dataset"
                p = np.full(data.n, -1, dtype=int)
                p[idx] = fold["y_pred"]
                plist.append(p)
            if plist:
                lpreds[m] = plist
        say(f"3. SOURCE HOLD-OUT, SolidiFI -> real-world, by era of the real-world test contract "
            f"(pooled over seeds {lseeds}; no interval). Training set: SolidiFI only, whose contracts "
            f"use no pre-0.5 construct (section 1).")
        for kind, arr, eras in (("declared", decl, DECLARED), ("syntax", syn, SYNTAX)):
            say(f"  by {kind} era")
            say(f"    {'model':<22}" + "".join(f"{e + ' (n=' + str(int((rw & (arr == e)).sum())) + ')':>26}" for e in eras))
            say(f"    {'':<22}" + "".join(f"{'acc   macro-F1  std.acc':>26}" for _ in eras))
            for m, plist in lpreds.items():
                row, cells = {}, []
                for e in eras:
                    r = summarise(rw & (arr == e), plist, boot=False)
                    row[e] = r
                    cells.append(f"{r['acc']:.3f}  {r['macro_f1']:.3f}  {r['std_acc']:.3f}")
                loso.setdefault(kind, {})[m] = row
                say(f"    {SHORT[m]:<22}" + "".join(f"{c:>26}" for c in cells))
            say("")
        # gap on the same contracts: hold-out (trained on SolidiFI only) minus main run
        # (cross-validated, real-world contracts in training); same subset, so the class
        # mix is the same on both sides
        say("4. TRANSFER GAP BY ERA: macro-F1 on the same real-world contracts, source hold-out "
            "(SolidiFI -> real-world) minus main run")
        gaps = {}
        for kind, arr, eras in (("declared", decl, DECLARED), ("syntax", syn, SYNTAX)):
            say(f"  by {kind} era")
            say(f"    {'model':<22}" + "".join(f"{e + ' (n=' + str(int((rw & (arr == e)).sum())) + ')':>30}" for e in eras))
            say(f"    {'':<22}" + "".join(f"{'main  hold-out    gap':>30}" for _ in eras))
            for m in lpreds:
                cells = []
                for e in eras:
                    cv, ho = main_res[kind][m][e]["macro_f1"], loso[kind][m][e]["macro_f1"]
                    gaps.setdefault(kind, {}).setdefault(m, {})[e] = ho - cv
                    cells.append(f"{cv:.3f}   {ho:.3f}  {ho - cv:+.3f}")
                say(f"    {SHORT[m]:<22}" + "".join(f"{c:>30}" for c in cells))
            say("")
        out["transfer_gap"] = gaps
    out["loso_solidifi_to_realworld"] = loso

    adir = run / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    (adir / "compiler_era.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (adir / "compiler_era.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
