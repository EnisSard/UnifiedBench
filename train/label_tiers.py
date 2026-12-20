"""
train/label_tiers.py
--------------------
Provenance-based label-confidence tiers, shared by the data loader (profile
notier3 removes Tier 3 labels from training) and the analysis scripts.

TIER RULES (applied per contract by script; no manual judgement)
  Documentation (D): the vulnerable location is documented -- SolidiFI (bug injected
      by the tool at a logged location) or SmartBugs Curated (curator
      @vulnerable_at_lines annotation in the original file). CGT labels carry no
      location.
  Consistency (C): no conflicting assertion. For CGT, a conflict is another source
      dataset in CGT's consolidated table stating that a property mapping to the SAME
      canonical class does NOT hold for the same source.
  Interpretation (I): the canonical class follows from the source label without
      reinterpretation. SWC-108 (state-variable default visibility) mapped to
      access_control is flagged as an interpretive mapping.
  Corroboration (E): number of CGT source datasets asserting the class.

  Tier 1  D and C and not I
  Tier 2  not D, C and not I
  Tier 3  a conflict across sources (not C) or an interpretive mapping (I)

CGT evidence is keyed by the pragma-insensitive fingerprint fp_sol2, so assessments
of copies that differ only in the declared compiler version count for one source.
Benchmark CGT files are named cgt__<fp_sol>.sol, and fp_sol is mapped to fp_sol2.
"""
import csv
from collections import defaultdict

import numpy as np

from train.config import DATA_DIR, LABELS

INTERPRETIVE_SWC = {108}


def _swc_map():
    from build_unified_dataset import SWC_MAP      # the mapping used to build the benchmark
    return SWC_MAP


def cgt_evidence():
    """(evidence, fp_to_fp2): evidence[fp_sol2] = {"pos": {class: {datasets}},
    "neg": {class: {datasets}}, "swcs": {class: {swc}}}; fp_to_fp2 maps fp_sol and
    fp_sol2 to fp_sol2."""
    ev = defaultdict(lambda: {"pos": defaultdict(set), "neg": defaultdict(set), "swcs": defaultdict(set)})
    fp_to_fp2 = {}
    SWC_MAP = _swc_map()
    with (DATA_DIR / "CGT" / "consolidated.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            fp1, fp2 = row.get("fp_sol", ""), row.get("fp_sol2") or row.get("fp_sol", "")
            if fp1:
                fp_to_fp2[fp1] = fp2
            if fp2:
                fp_to_fp2[fp2] = fp2
            try:
                swc = int(row.get("swc", ""))
            except ValueError:
                continue
            if swc not in SWC_MAP or row.get("dataset", "").lower() == "solidifi":
                continue
            cls = SWC_MAP[swc]
            holds = row.get("property_holds", "").lower()
            if holds == "t":
                ev[fp2]["pos"][cls].add(row["dataset"])
                ev[fp2]["swcs"][cls].add(swc)
            elif holds == "f":
                ev[fp2]["neg"][cls].add(row["dataset"])
    return ev, fp_to_fp2


def smartbugs_annotated():
    out = {}
    for p in (DATA_DIR / "smartbugs-curated" / "dataset").rglob("*.sol"):
        out[p.name] = "@vulnerable_at_lines" in p.read_text(encoding="utf-8", errors="ignore")
    return out


def assign_tiers(names, labels, sub):
    """Tier (1/2/3) and evidence flags per contract. `sub` is 'solidifi' |
    'smartbugs' | 'cgt' (train.data_loader.subsource_of)."""
    ev, fp_to_fp2 = cgt_evidence()
    sb = smartbugs_annotated()
    tiers, info = [], []
    for n, y, s in zip(names, labels, sub):
        cls = LABELS[y]
        if s == "solidifi":
            d, c, i, e = True, True, False, 0
        elif s == "smartbugs":
            raw = n.split("__", 1)[1]
            d, c, i, e = sb.get(raw, False), True, False, 0
        else:
            fp = n.split("__", 1)[1].rsplit(".", 1)[0]
            r = ev.get(fp_to_fp2.get(fp, fp))
            pos = r["pos"].get(cls, set()) if r else set()
            neg = (r["neg"].get(cls, set()) - pos) if r else set()
            swcs = r["swcs"].get(cls, set()) if r else set()
            d, c = False, not neg
            i = bool(swcs) and swcs <= INTERPRETIVE_SWC
            e = len(pos)
        t = 1 if (d and c and not i) else (2 if (c and not i) else 3)
        tiers.append(t)
        info.append(dict(doc=d, consistent=c, interpretive=i, n_sources=e))
    return np.array(tiers), info
