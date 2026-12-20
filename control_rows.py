"""
control_rows.py
---------------
The paper's main tables with the two control models (tfidf_lr, static_xgb, see
train/models/control_models.py) added as reference rows. Saved predictions only.

analyze_results.py, additional_analyses.py and extra_checks.py keep the eight compared
models (and their Holm adjustment over 28 pairs); this script calls the same functions
with the controls appended, using the same random seeds and draw order, so the rows of
the eight models come out identical to those reports (checked below) and the control
rows are computed exactly the same way.

    UB_PROFILE=main python control_rows.py [--run results/main]

Writes <run>/analysis/with_controls.txt and with_controls.json.
"""
import argparse
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

os.environ.setdefault("UB_PROFILE", "main")
import analyze_results as ar  # noqa: E402
import extra_checks as ec  # noqa: E402
import additional_analyses as ra  # noqa: E402

CONTROLS = ["tfidf_lr", "static_xgb"]
NAMES = {"tfidf_lr": "TF-IDF+LR (control)", "static_xgb": "Static XGB (control)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ar.RESULTS_DIR / "main"))
    run = Path(ap.parse_args().run)
    out = run / "analysis"
    # tier_section writes label_confidence_tiers.csv to ra.OUT (default: the main run folder);
    # send it to a scratch folder instead and check it equals the run's own file
    scratch = Path(os.environ.get("TEMP", ".")) / "control_rows_tiers"
    scratch.mkdir(parents=True, exist_ok=True)
    ra.OUT = scratch
    ra.RUN_LABEL = ec.RUN_LABEL = run.name
    for m, nm in NAMES.items():
        ar.MODEL_NAME[m] = nm
        ra.SHORT[m] = nm.split(" (")[0]
        ec.SHORT[m] = nm.split(" (")[0]

    data = ar.Data()
    eight = list(ar.MODEL_ORDER)
    ar.MODEL_ORDER[:] = eight + CONTROLS          # load_run_dir and loso read only MODEL_ORDER
    repeats = ar.load_run_dir(run / "repeats")
    seeds = sorted(repeats)
    models = [m for m in eight + CONTROLS if all(m in repeats[s] for s in seeds)]
    assert all(c in models for c in CONTROLS), "control predictions missing"
    oof = {m: [ar.oof_predictions(repeats[s][m], data)[0] for s in seeds] for m in models}
    L, R = [], {"seeds": seeds, "models": models}
    say = L.append

    # ---- as analyze_results.main: same rng, same order of draws
    rng = np.random.default_rng(12345)
    fl = ar.fold_level(repeats, models, data)
    W = ar.bootstrap_weights(data, 5000, rng)
    src, pw = ar.source_level(oof, models, data, W)
    ref = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    for m in ref["models"]:                       # the eight models must reproduce the report
        for sub in ("all", "solidifi", "realworld", "smartbugs", "cgt"):
            a, b = src[m][sub], ref["source_level"]["by_model"][m][sub]
            assert abs(a["mean"] - b["mean"]) < 1e-12 and np.allclose(a["ci95_bootstrap"], b["ci95_bootstrap"]), (m, sub)
        assert abs(fl["table"][m]["macro_f1"]["mean"] - ref["fold_level"]["table"][m]["macro_f1"]["mean"]) < 1e-12
    say(f"main with the two controls; {len(seeds)} repeats; eight-model rows checked identical to analysis.json")
    say("")
    say(f"A. FOLD LEVEL (mean +/- SD over 50 folds; 95% CI corrected t, ratio {fl['test_train_ratio']:.3f})")
    say(f"  {'model':<22}{'macro-F1':>16}{'CI':>18}{'accuracy':>16}{'MCC':>16}{'s/fold':>8}")
    for m in models:
        t = fl["table"][m]
        f = lambda k: f"{t[k]['mean']:.3f} +/- {t[k]['sd']:.3f}"
        say(f"  {ar.MODEL_NAME[m]:<22}{f('macro_f1'):>16}{'[%.3f, %.3f]' % tuple(t['macro_f1']['ci95']):>18}"
            f"{f('accuracy'):>16}{f('mcc'):>16}{t['train_time_s']:>8.1f}")
    R["fold_level"] = {m: fl["table"][m] for m in models}
    for c in CONTROLS:
        for m in ar.MODEL_ORDER:
            k = f"{m}|{c}" if f"{m}|{c}" in fl["pairwise_macro_f1"] else f"{c}|{m}"
            if k in fl["pairwise_macro_f1"] and m in ("smartbert", "codebert"):
                e = fl["pairwise_macro_f1"][k]
                sign = 1 if k.startswith(m) else -1
                say(f"  fold level {ar.MODEL_NAME[m]} - {NAMES[c]}: {sign * e['diff']:+.3f}, corrected t p={e['p']:.3f} (unadjusted)")
    say("")
    say("B. SOURCE LEVEL macro-F1 (pooled out-of-fold, mean over repeats; 95% clone-group bootstrap, 5000)")
    say(f"  {'model':<22}{'all':>8}{'SolidiFI':>10}{'real-world [CI]':>24}{'SmartBugs':>11}{'CGT':>8}{'gap [CI]':>28}{'RW SD':>7}")
    for m in models:
        s = src[m]
        g = s["gap_realworld_minus_solidifi"]
        say(f"  {ar.MODEL_NAME[m]:<22}{s['all']['mean']:>8.3f}{s['solidifi']['mean']:>10.3f}"
            f"{'%.3f [%.3f, %.3f]' % (s['realworld']['mean'], *s['realworld']['ci95_bootstrap']):>24}"
            f"{s['smartbugs']['mean']:>11.3f}{s['cgt']['mean']:>8.3f}"
            f"{'%+.3f [%+.3f, %+.3f]' % (g['mean'], *g['ci95_bootstrap']):>28}{s['realworld']['sd_over_repeats']:>7.3f}")
    R["source_level"] = {m: {k: {kk: vv for kk, vv in v.items() if kk != "per_repeat"} if isinstance(v, dict) else v
                             for k, v in src[m].items()} for m in models}
    say("  paired bootstrap, transformer minus control (p unadjusted, two-sided):")
    R["paired_vs_controls"] = {}
    for sub in ("realworld", "smartbugs", "cgt", "solidifi"):
        for m in ("smartbert", "codebert"):
            for c in CONTROLS:
                k, sign = (f"{m}|{c}", 1) if f"{m}|{c}" in pw[sub] else (f"{c}|{m}", -1)
                e = pw[sub][k]
                lo, hi = sorted(sign * np.array(e["ci95_bootstrap"]))
                R["paired_vs_controls"][f"{sub}:{m}-{c}"] = {"diff": sign * e["diff"], "ci95": [lo, hi], "p": e["p"]}
                say(f"    {sub:<10} {ar.MODEL_NAME[m]:<10} - {NAMES[c]:<22} {sign * e['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={ar.fmt_p(e['p'])}")
    say("")

    # compilable subset (ETH2Vec matched)
    elig = ar.oof_predictions(repeats[seeds[0]]["eth2vec"], data)[1]
    flm = ar.fold_level(repeats, models, data, restrict=elig)
    srcm, _ = ar.source_level(oof, models, data, W, restrict=elig)
    say(f"C. COMPILABLE SUBSET ({int(elig.sum())} contracts): fold macro-F1 [corr. CI], real-world pooled [boot CI]")
    for m in models:
        t = flm["table"][m]["macro_f1"]
        r = srcm[m]["realworld"]
        say(f"  {ar.MODEL_NAME[m]:<22}{t['mean']:.3f} [{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}]   "
            f"{r['mean']:.3f} [{r['ci95_bootstrap'][0]:.3f}, {r['ci95_bootstrap'][1]:.3f}]")
    say("")

    # LOSO, as analyze_results.main (second draw of the same rng)
    lo = ar.loso(run / "loso", data, 5000, rng)
    say("D. LEAVE-ONE-SOURCE-OUT macro-F1 (mean +/- SD over seeds [min, max])")
    for d in sorted(lo):
        for m in models:
            if m in lo[d]:
                parts = [f"{sub} {v['mean']:.3f} +/- {v['sd_over_seeds']:.3f} [{v['min']:.3f}, {v['max']:.3f}]"
                         for sub, v in lo[d][m].items() if isinstance(v, dict)]
                say(f"  {d:<22}{ar.MODEL_NAME[m]:<22}" + "; ".join(parts))
    R["loso"] = lo
    say("")

    # tiers, real-world per class, length: additional_analyses functions (B = 2000, seed 12345)
    rng2 = np.random.default_rng(12345)
    W2 = ar.bootstrap_weights(data, ra.N_BOOT, rng2)
    from transformers import AutoTokenizer
    from train.data_loader import load_records
    texts, _, _, _, names = load_records()
    tok = AutoTokenizer.from_pretrained("web3se/SmartBERT-v3")
    ntok = np.array([len(tok(t, add_special_tokens=False, verbose=False)["input_ids"]) for t in texts])
    ra.lines_out.clear()
    buf = io.StringIO()
    with redirect_stdout(buf):
        R["tiers"], _ = ra.tier_section(data, names, oof, models, W2)
        R["per_class_realworld"] = ra.per_class_section(data, oof, models, W2)
        R["length"] = ra.length_section(data, ntok, oof, models, W2)
    same = (scratch / "label_confidence_tiers.csv").read_bytes() == (out / "label_confidence_tiers.csv").read_bytes()
    assert same, "tiers differ from the run's label_confidence_tiers.csv"
    L += ["E. additional_analyses sections with the controls (tiers, real-world per class, length)"] + list(ra.lines_out)
    say("")

    # CGT-only per class and macro-F1: extra_checks (B = 2000, seed 12345)
    rng3 = np.random.default_rng(12345)
    W3 = ar.bootstrap_weights(data, ec.N_BOOT, rng3)
    ec.lines.clear()
    with redirect_stdout(io.StringIO()):
        R["cgt_per_class"] = ec.cgt_per_class(data, oof, models, W3)
    L += ["F. extra_checks CGT-only section with the controls"] + list(ec.lines)

    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    (out / "with_controls.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "with_controls.json").write_text(json.dumps(_clean(R), indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
