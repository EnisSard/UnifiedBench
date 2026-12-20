"""
contamination_check.py
----------------------
Empirical memorisation check for SmartBERT (web3se/SmartBERT-v3), whose pre-training
corpus of Solidity code cannot be inspected and may contain the public SmartBugs and
CGT contracts.

For every contract, 15% of the tokens of up to 6 evenly spaced 510-token chunks are
masked (fixed random seed) and SmartBERT's masked-LM loss on them is measured. A
contract seen during pre-training is expected to have a markedly lower loss
(memorisation). We then ask whether SmartBERT's real-world classification advantage
over CodeBERT (which was not pre-trained on Solidity) concentrates on the
low-loss, i.e. most familiar, contracts. If the advantage came from memorised
contracts, it should be largest in the lowest-loss quartile and vanish in the others.

    UB_PROFILE=main python contamination_check.py [--run results/main]
Writes <run>/analysis/contamination_report.txt, contamination.json and the per-contract
losses (contamination_losses.csv).

When <run>/analysis/smartbert_overlap.csv exists (smartbert_overlap_check.py), the report
also asks whether the loss separates the real-world contracts that occur in the dataset
listed as SmartBERT's training data from those that do not, i.e. how well the loss works
as a membership test here (AUC 0.5 = no separation).
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

os.environ.setdefault("UB_PROFILE", "main")
from analyze_results import Data, load_run_dir, oof_predictions
from train.data_loader import load_records
from train.features.fused_features import pick_evenly
from pathlib import Path

ROOT = Path(__file__).parent
RUN = ROOT / "results" / "main"
OUT = RUN / "analysis"


def mlm_losses(texts, ckpt="web3se/SmartBERT-v3", mask_frac=0.15, max_chunks=6, seed=0):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForMaskedLM.from_pretrained(ckpt).to(dev).eval()
    rng = np.random.default_rng(seed)
    special = set(tok.all_special_ids)
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False, verbose=False)["input_ids"]
        chunks = pick_evenly([ids[j:j + 510] for j in range(0, max(len(ids), 1), 510)] or [[]], max_chunks)
        tot, n = 0.0, 0
        for c in chunks:
            if len(c) < 10:
                continue
            row = torch.tensor([[tok.cls_token_id] + c + [tok.sep_token_id]])
            cand = [i + 1 for i, x in enumerate(c) if x not in special]
            k = max(1, int(round(mask_frac * len(cand))))
            pos = rng.choice(cand, k, replace=False)
            labels = torch.full_like(row, -100)
            labels[0, pos] = row[0, pos]
            inp = row.clone()
            inp[0, pos] = tok.mask_token_id
            with torch.no_grad():
                loss = model(input_ids=inp.to(dev), labels=labels.to(dev)).loss.item()
            tot += loss * k
            n += k
        out.append(tot / n if n else np.nan)
    return np.array(out)


def main():
    global RUN, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN), help="run folder with repeats/ (default results/main)")
    RUN = Path(ap.parse_args().run)
    OUT = RUN / "analysis"
    OUT.mkdir(parents=True, exist_ok=True)
    texts, labels, groups, sources, names = load_records()
    data = Data()
    assert len(names) == data.n
    loss = mlm_losses(texts)
    with (OUT / "contamination_losses.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["contract_identifier", "source", "mlm_loss"])
        for nm, sub, v in zip(names, data.sub, loss):
            w.writerow([nm, sub, f"{v:.6f}"])
    rep = load_run_dir(RUN / "repeats")
    seeds = sorted(rep)
    acc = {m: np.mean([(oof_predictions(rep[s][m], data)[0] == data.y) for s in seeds], axis=0)
           for m in ("smartbert", "codebert")}
    lines = ["SmartBERT masked-LM loss (nats/token, 15% masked, up to 6 chunks) and classification accuracy",
             f"{'subset':<12}{'n':>5}{'median loss':>13}{'IQR':>18}{'share < 0.3':>13}"]
    R = {"loss": {}}
    for s in ("solidifi", "smartbugs", "cgt"):
        mk = data.sub == s
        v = loss[mk]
        R["loss"][s] = dict(n=int(mk.sum()), median=float(np.nanmedian(v)), q1=float(np.nanpercentile(v, 25)),
                            q3=float(np.nanpercentile(v, 75)), share_below_0_3=float(np.nanmean(v < 0.3)))
        lines.append(f"{s:<12}{int(mk.sum()):>5}{np.nanmedian(v):>13.3f}"
                     f"{f'{np.nanpercentile(v, 25):.3f}-{np.nanpercentile(v, 75):.3f}':>18}{np.nanmean(v < 0.3):>13.2f}")
    rw = data.masks["realworld"] & ~np.isnan(loss)
    q = np.nanpercentile(loss[rw], [25, 50, 75])
    bins = np.digitize(loss, q)
    lines += ["", "Real-world contracts by SmartBERT loss quartile (Q1 = most familiar); accuracy mean over 10 repeats",
              f"{'quartile':<10}{'n':>5}{'loss range':>18}{'SmartBERT acc':>15}{'CodeBERT acc':>14}{'advantage':>11}"]
    R["quartiles"] = []
    for b in range(4):
        mk = rw & (bins == b)
        a, c = float(acc["smartbert"][mk].mean()), float(acc["codebert"][mk].mean())
        R["quartiles"].append(dict(q=b + 1, n=int(mk.sum()), lo=float(loss[mk].min()), hi=float(loss[mk].max()),
                                   smartbert_acc=a, codebert_acc=c, advantage=a - c))
        lines.append(f"Q{b + 1:<9}{int(mk.sum()):>5}{f'{loss[mk].min():.2f}-{loss[mk].max():.2f}':>18}{a:>15.3f}{c:>14.3f}{a - c:>+11.3f}")
    from scipy import stats
    rho = stats.spearmanr(loss[rw], acc["smartbert"][rw] - acc["codebert"][rw])
    R["spearman_loss_vs_advantage"] = [float(rho[0]), float(rho[1])]
    lines.append(f"Spearman(loss, SmartBERT-CodeBERT accuracy advantage) over real-world contracts: rho={rho[0]:+.3f}, p={rho[1]:.3f}")

    ov_path = OUT / "smartbert_overlap.csv"
    if ov_path.exists():
        ov = {r["contract_identifier"]: r for r in csv.DictReader(ov_path.open(encoding="utf-8"))}
        cont = np.array([float(ov[nm]["max_containment"]) for nm in names])
        addr = np.array([ov[nm]["address_match"] == "1" for nm in names])
        lines += ["", "Does the loss detect membership? Real-world contracts, exposed = address in SmartBERT's listed "
                  "training data or >= thr of the token 5-grams in one of its contracts (smartbert_overlap.csv).",
                  "AUC = probability that an exposed contract has a LOWER loss than an unexposed one (0.5 = no separation).",
                  f"{'subset':<11}{'thr':>5}{'exposed':>9}{'unexposed':>11}{'median loss exp / unexp':>26}{'AUC':>8}"]
        R["membership"] = []
        for sname, smask in (("real-world", rw), ("SmartBugs", rw & (data.sub == "smartbugs")),
                             ("CGT", rw & (data.sub == "cgt"))):
            for thr in (0.3, 0.5, 0.7):
                ex = smask & (addr | (cont >= thr))
                un = smask & ~(addr | (cont >= thr))
                if ex.sum() < 5 or un.sum() < 5:
                    lines.append(f"{sname:<11}{thr:>5.1f}{int(ex.sum()):>9}{int(un.sum()):>11}   too few to compare")
                    continue
                u = stats.mannwhitneyu(loss[un], loss[ex], alternative="two-sided")
                auc = float(u.statistic / (un.sum() * ex.sum()))
                R["membership"].append(dict(subset=sname, thr=thr, n_exposed=int(ex.sum()), n_unexposed=int(un.sum()),
                                            median_exposed=float(np.median(loss[ex])),
                                            median_unexposed=float(np.median(loss[un])), auc=auc, p=float(u.pvalue)))
                lines.append(f"{sname:<11}{thr:>5.1f}{int(ex.sum()):>9}{int(un.sum()):>11}"
                             f"{f'{np.median(loss[ex]):.3f} / {np.median(loss[un]):.3f}':>26}{auc:>8.3f}  (p={u.pvalue:.3g})")
    (OUT / "contamination.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    (OUT / "contamination_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
