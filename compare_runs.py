"""
compare_runs.py
---------------
Compares a variant run with the reference run (main) on the same repeat seeds and
the same contracts, from saved out-of-fold predictions. Nothing is trained.

    py compare_runs.py notier3              # variant vs main (or a summary if
    py compare_runs.py noise20 --ref main   #  main has no matching seeds yet)
    py compare_runs.py main                      # summary of one run

For every model it reports macro-F1 pooled over the common repeats on:
    all        every scored contract
    SolidiFI   the synthetic contracts
    real       the real-world contracts (SmartBugs Curated + CGT)
    real T1-2  real-world contracts without the Tier 3 (contested) labels
and, against the reference, the difference with a 95% clone-group bootstrap interval
(clone families resampled within each source; 2000 resamples). Only single-label
contracts present in both runs are compared (multilabel adds multi-label contracts for
training only; they are never scored). Macro-F1 uses the scikit-learn convention of
the paper (classes present in the true or predicted labels, zero_division = 0).

Each run's predictions are first exported per contract name (by a subprocess with
that run's UB_PROFILE) to results/<run>/analysis/oof_by_name.json.
Output: results/<variant>/analysis/compare_vs_<ref>.txt / .json (or summary.txt).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.resolve()
K = 6
SUBSETS = ("all", "solidifi", "real", "real_t12")
SUBSET_NAME = {"all": "all", "solidifi": "SolidiFI", "real": "real-world", "real_t12": "real T1-2"}


def export(profile: str, run_dir: Path) -> None:
    """Runs in a subprocess with UB_PROFILE=profile."""
    from train.data_loader import load_records, subsource_of
    from train.label_tiers import assign_tiers
    _, labels, groups, sources, names = load_records()
    tiers, _ = assign_tiers(names, labels, [subsource_of(n) for n in names])
    out = {"profile": profile, "y": {}, "group": {}, "source": {}, "tier": {}, "preds": {}}
    for n, y, g, s, t in zip(names, labels, groups, sources, tiers.tolist()):
        if n in out["y"] and out["y"][n] != y:       # multi-label contract (several rows)
            out["y"][n] = -1
            continue
        out["y"][n], out["group"][n], out["source"][n], out["tier"][n] = y, g, s, t
    for d in sorted((run_dir / "repeats").glob("seed_*")):
        seed = d.name.split("_")[1]
        for f in sorted(d.glob("*/fold_results.json")):
            model = f.parent.name
            res = json.loads(f.read_text(encoding="utf-8"))
            pred = {}
            for fold in res["folds"]:
                idx = fold.get("eval_idx", fold["test_idx"])
                ml = fold.get("multilabel_mask", [0] * len(idx))
                for i, yt, yp, m in zip(idx, fold["y_true"], fold["y_pred"], ml):
                    n = names[i]
                    if m or out["y"].get(n, -1) < 0:
                        continue
                    assert out["y"][n] == yt, f"label mismatch for {n} in {f}"
                    pred[n] = int(yp)
            out["preds"].setdefault(model, {})[seed] = pred
    p = run_dir / "analysis" / "oof_by_name.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    print(f"[EXPORT] {profile}: {len(out['preds'])} models -> {p}")


def load_export(profile: str) -> dict:
    run_dir = ROOT / "results" / profile
    p = run_dir / "analysis" / "oof_by_name.json"
    newest = max((f.stat().st_mtime for f in (run_dir / "repeats").rglob("fold_results.json")), default=0)
    if not p.exists() or p.stat().st_mtime < newest:
        env = dict(os.environ, UB_PROFILE=profile, PYTHONHASHSEED="0")
        subprocess.run([sys.executable, str(Path(__file__)), "--export", profile], cwd=ROOT, env=env, check=True)
    return json.loads(p.read_text())


def cm_batch(y, p, W):
    """Weighted confusion matrices, one per row of W: (B, K, K)."""
    codes = y * K + p
    M = np.zeros((len(codes), K * K))
    M[np.arange(len(codes)), codes] = 1
    return (W @ M).reshape(-1, K, K)


def f1_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(-1) + cm.sum(-2)
    present = denom > 0
    f1 = np.where(present, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", nargs="?")
    ap.add_argument("--ref", default="main")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--export", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.export:
        return export(a.export, ROOT / "results" / a.export)

    V = load_export(a.variant)
    R = load_export(a.ref) if a.ref != a.variant and (ROOT / "results" / a.ref / "repeats").exists() else None
    def common_seeds(runs, ms):
        return sorted(set.intersection(*[set(E["preds"][m]) for E in runs for m in ms])) if ms else []

    models = [m for m in V["preds"] if R and m in R["preds"]]
    seeds = common_seeds([V, R], models) if models else []
    compare = bool(seeds)
    if not compare:                                  # no reference yet: summary of the variant
        models = list(V["preds"])
        seeds = common_seeds([V], models)
    base = R if compare else V
    names = sorted(n for n in V["y"] if V["y"][n] >= 0 and (not compare or R["y"].get(n, -1) == V["y"][n]))
    names = [n for n in names if all(n in V["preds"][m][s] and (not compare or n in R["preds"][m][s])
                                     for m in models for s in seeds)]
    y = np.array([base["y"][n] for n in names])
    src = np.array([base["source"][n] for n in names])
    tier = np.array([base["tier"][n] for n in names])
    grp = np.array([base["group"][n] for n in names], dtype=object)
    masks = {"all": np.ones(len(names), bool), "solidifi": src == "solidifi", "real": src == "realworld",
             "real_t12": (src == "realworld") & (tier < 3)}

    rng = np.random.default_rng(0)
    W = np.zeros((a.n_boot, len(names)))
    for s in ("solidifi", "realworld"):
        m = src == s
        g_ids, inv = np.unique(grp[m], return_inverse=True)
        W[:, m] = rng.multinomial(len(g_ids), np.full(len(g_ids), 1 / len(g_ids)), size=a.n_boot)[:, inv]

    def scores(E, model, sub):
        msk = masks[sub]
        yy = np.concatenate([y[msk]] * len(seeds))
        pp = np.concatenate([np.array([E["preds"][model][s][n] for n in names])[msk] for s in seeds])
        point = f1_from_cm(cm_batch(yy, pp, np.ones((1, len(yy)))))[0]
        boot = f1_from_cm(cm_batch(yy, pp, np.tile(W[:, msk], len(seeds))))
        return point, boot

    title = (f"{a.variant} vs {a.ref}" if compare else f"{a.variant} (summary)" if a.variant == a.ref
             else f"{a.variant} (summary; {a.ref} has no matching seeds yet)")
    L = [title, f"seeds {', '.join(seeds)}; {len(names)} contracts ({int(masks['solidifi'].sum())} SolidiFI, "
                f"{int(masks['real'].sum())} real-world, of which {int((masks['real'] & (tier == 3)).sum())} Tier 3); "
                f"macro-F1 pooled over the seeds", ""]
    out = {"variant": a.variant, "ref": a.ref if compare else None, "seeds": seeds, "n": len(names), "models": {}}
    head = "  ".join(f"{SUBSET_NAME[s]:>24}" for s in SUBSETS)
    L.append(f"{'model':<16}{head}")
    for m in models:
        cells, rec = [], {}
        for sub in SUBSETS:
            if masks[sub].sum() == 0:
                cells.append(f"{'-':>24}")
                continue
            v, vb = scores(V, m, sub)
            if compare:
                r, rb = scores(R, m, sub)
                lo, hi = np.percentile(vb - rb, [2.5, 97.5])
                cells.append(f"{r:.3f}->{v:.3f} {v - r:+.3f}[{lo:+.2f},{hi:+.2f}]".rjust(24))
                rec[sub] = {"ref": r, "variant": v, "diff": v - r, "ci": [lo, hi]}
            else:
                lo, hi = np.percentile(vb, [2.5, 97.5])
                cells.append(f"{v:.3f} [{lo:.3f},{hi:.3f}]".rjust(24))
                rec[sub] = {"variant": v, "ci": [lo, hi]}
        L.append(f"{m:<16}" + "  ".join(cells))
        out["models"][m] = rec
    if compare:
        L += ["", "cells: reference -> variant, difference [95% clone-group bootstrap interval]"]
    txt = "\n".join(L) + "\n"
    stem = f"compare_vs_{a.ref}" if compare else "summary"
    d = ROOT / "results" / a.variant / "analysis"
    (d / f"{stem}.txt").write_text(txt, encoding="utf-8")
    (d / f"{stem}.json").write_text(json.dumps(out, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
