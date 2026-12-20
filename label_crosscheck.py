"""
label_crosscheck.py
-------------------
Cross-checks benchmark labels against the other assessment campaigns recorded in
CGT's consolidated table. No model is involved.

For every SmartBugs Curated contract in the benchmark, the CGT row of its
SmartBugs entry (dataset "SBcurated", matched by file name) gives CGT's source
fingerprint fp_sol; every row of ANOTHER campaign with the same fp_sol is an
independent assessment of the same source. For every CGT contract in the
benchmark, the same is done with its own fingerprint. An assessment
  confirms     the label if it states that a property of the same canonical class holds,
  contradicts  the label if it states that such a property does NOT hold,
  is unrelated if its property maps to another class or to none.

    python label_crosscheck.py            -> results/label_crosscheck.txt / .json

Limits: only contracts that another campaign also assessed can be checked, and
the other campaigns are themselves tool-evaluation labels, not an expert audit.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_unified_dataset import SWC_MAP, CGT_ROOT

ROOT = Path(__file__).parent.resolve()
MANIFEST = ROOT / "data" / "expanded_real_world_set" / "reproducibility_manifest.csv"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.parse_args()
    manifest = MANIFEST
    suffix = ""
    rows = list(csv.DictReader((CGT_ROOT / "consolidated.csv").open(encoding="utf-8"), delimiter=";"))
    by_fp = defaultdict(list)
    for r in rows:
        by_fp[r["fp_sol"]].append(r)
        if r.get("fp_sol2"):                # CGT's pragma-insensitive fingerprint
            by_fp[r["fp_sol2"]].append(r)
    sb_fp = {}
    for r in rows:
        if r["dataset"] == "SBcurated":
            sb_fp.setdefault(r["id"], set()).add(r["fp_sol"])

    def canon(r):
        try:
            return SWC_MAP.get(int(r["swc"]))
        except ValueError:
            return None

    man = [r for r in csv.DictReader(manifest.open(encoding="utf-8")) if r["inclusion_decision"] == "Included"]
    out, lines = {"smartbugs": [], "cgt": []}, []
    say = lines.append
    for r in man:
        name, label = r["contract_identifier"], r["category"]
        if r["original_dataset"].startswith("smartbugs"):
            stem = name.replace("sb_curated__", "").rsplit(".", 1)[0]
            fps = sb_fp.get(stem, set())
            own = {"SBcurated"}
            key = "smartbugs"
        else:
            # CGT files are stored as cgt__<fp>.sol (fp = the lookup fingerprint)
            stem = name.replace("cgt__", "").rsplit(".", 1)[0]
            fps = {stem}
            own = set(r["original_dataset"].replace("CGT (", "").rstrip(")").split("+"))
            key = "cgt"
        conf, contra, unrel, seen = set(), set(), set(), set()
        for fp in fps:
            for a in by_fp.get(fp, []):
                if a["dataset"] in own or a["dataset"] == "SolidiFI":
                    continue
                seen.add(a["dataset"])
                c = canon(a)
                holds = a["property_holds"].lower() == "t"
                if c == label and holds:
                    conf.add(a["dataset"])
                elif c == label and not holds:
                    contra.add(a["dataset"])
                else:
                    unrel.add(a["dataset"])
        out[key].append({"contract": name, "label": label, "matched": bool(fps), "other_campaigns": sorted(seen),
                         "confirm": sorted(conf), "contradict": sorted(contra), "unrelated_only": sorted(unrel - conf - contra)})

    for key in ("smartbugs", "cgt"):
        L = out[key]
        assessed = [x for x in L if x["other_campaigns"]]
        n_conf = sum(bool(x["confirm"]) for x in assessed)
        n_contra = sum(bool(x["contradict"]) and not x["confirm"] for x in assessed)
        n_both = sum(bool(x["contradict"]) and bool(x["confirm"]) for x in assessed)
        n_unrel = sum(not x["confirm"] and not x["contradict"] for x in assessed)
        say(f"{key}: {len(L)} contracts, {sum(x['matched'] for x in L)} matched in CGT, "
            f"{len(assessed)} also assessed by another campaign")
        say(f"  confirmed by another campaign: {n_conf}; contradicted only: {n_contra}; "
            f"confirmed and contradicted: {n_both}; other campaigns assessed other classes only: {n_unrel}")
        say(f"  by class (assessed / confirmed / contradicted): " + ", ".join(
            f"{c}: {sum(x['label'] == c for x in assessed)}/{sum(x['label'] == c and bool(x['confirm']) for x in assessed)}"
            f"/{sum(x['label'] == c and bool(x['contradict']) for x in assessed)}"
            for c in sorted({x['label'] for x in L})))
        say(f"  campaigns: {dict(Counter(d for x in assessed for d in x['other_campaigns']))}")
        for x in assessed:
            if x["contradict"]:
                say(f"    contradicted: {x['contract']} ({x['label']}) by {x['contradict']}; confirmed by {x['confirm']}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"label_crosscheck{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "results" / f"label_crosscheck{suffix}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
