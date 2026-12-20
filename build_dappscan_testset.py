"""
build_dappscan_testset.py
-------------------------
External test set from DAppSCAN (Zheng et al., IEEE TSE 2024): Solidity files of
real DApp projects whose weaknesses were taken from professional audit reports and
mapped to SWC IDs. Used as an external test set (independently audited, newer and
differently selected). Nothing is trained here.

Input: a checkout of https://github.com/InPlusLab/DAppSCAN with at least
DAppSCAN-source/SWCsource (one JSON of annotations per Solidity file) and the
annotated files under DAppSCAN-source/contracts. The repository carries no licence
file of its own and many files keep the licence of their original project, so its
contracts are not redistributed; the manifest written here holds paths,
hashes and labels only.

Label mapping (the benchmark's own SWC definitions):
  SWC-101 arithmetic                SWC-107 reentrancy
  SWC-104 unchecked_low_level_calls SWC-114 front_running
  SWC-116 time_manipulation
  SWC-105, 106, 108, 112, 115 access_control (a file whose only access-control
      evidence is SWC-108, state-variable default visibility, is flagged
      'interpretive', as in the benchmark's label tiers)
Other SWC IDs (e.g. SWC-100, 102, 103, 135) are not one of the six classes and are
ignored for the label; they are kept in the manifest.

Selection
  1. files whose annotations map to exactly ONE of the six classes;
  2. exact duplicates (comments, string contents, whitespace and the pragma
     ignored, as for the benchmark) are merged; a duplicate set whose files carry
     different classes is excluded;
  3. files that are exact duplicates of a benchmark contract are
     excluded.
Groups for the clone-group bootstrap: files of the same DApp project (audit folder
with the audit company removed) and near-copies (each file shares at least half of
its token 5-grams with the other) are put in one group (union-find).
Recorded per file: SWC IDs, declared pragma and era, number of import statements
(the models read one file, without its imports), and the highest share of its token
5-grams found in any single benchmark contract (near-copies of benchmark code are
reported, not excluded).

    PYTHONHASHSEED=0 python build_dappscan_testset.py --dappscan <DAppSCAN checkout>

Writes data/external_dappscan/<class>/<id>.sol and data/external_dappscan/manifest.csv
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("UB_PROFILE", "main")          # the benchmark for the overlap checks
import build_unified_dataset as bud                   # noqa: E402
from train.config import (DATA_DIR, EXPANDED_DIR, SYNTHETIC_DIR, MANIFEST,  # noqa: E402
                          SYNTHETIC_MANIFEST)
from compiler_era_check import declared_era           # noqa: E402

OUT_DIR = DATA_DIR / "external_dappscan"
SWC_CLASS = {101: "arithmetic", 107: "reentrancy", 104: "unchecked_low_level_calls",
             114: "front_running", 116: "time_manipulation",
             105: "access_control", 106: "access_control", 108: "access_control",
             112: "access_control", 115: "access_control"}
K = 5
TOKEN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|0x[0-9a-fA-F]+|\d+|==|!=|<=|>=|&&|\|\||\+\+|--|[-+*/%=<>!&|^~?:;,.(){}\[\]]")
STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
IMPORT = re.compile(r"^\s*import\b", re.M)


def shingles(code: str) -> set:
    toks = TOKEN.findall(STRING.sub('""', bud.strip_comments(code)))
    return {hash(" ".join(toks[i:i + K])) for i in range(max(len(toks) - K + 1, 0))}


def project_key(audit_folder: str) -> str:
    """'openzeppelin-Fei_Protocol' and 'consensys-Fei_Protocol' -> 'feiprotocol'."""
    company, _, project = audit_folder.partition("-")
    p = re.sub(r"\[.*?\]|\(.*?\)", " ", project or audit_folder).lower()
    p = p.replace(company.lower(), " ")
    p = re.sub(r"\b(security|audit|report|signed|smart|contracts?|review|final|v\d+(\.\d+)*)\b", " ", p)
    return re.sub(r"[^a-z0-9]", "", p) or re.sub(r"[^a-z0-9]", "", audit_folder.lower())


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dappscan", required=True, help="root of a DAppSCAN checkout")
    a = ap.parse_args()
    root = Path(a.dappscan).resolve()
    ann_dir = root / "DAppSCAN-source" / "SWCsource"
    assert ann_dir.is_dir(), f"no annotations under {ann_dir}"

    # ── 1. annotated files with exactly one of the six classes ──
    recs, n_ann, n_multi, n_none = [], 0, 0, 0
    for jf in sorted(ann_dir.rglob("*.json")):
        n_ann += 1
        d = json.loads(jf.read_text(encoding="utf-8"))
        swcs = sorted({int(m.group(1)) for s in d.get("SWCs", [])
                       for m in [re.match(r"SWC-(\d+)", s.get("category", ""))] if m})
        classes = {SWC_CLASS[i] for i in swcs if i in SWC_CLASS}
        if len(classes) != 1:
            n_multi += len(classes) > 1
            n_none += not classes
            continue
        rel = d["filePath"]
        path = root / rel
        assert path.exists(), f"annotated file missing from the checkout: {rel}"
        cls = next(iter(classes))
        cls_swcs = [i for i in swcs if i in SWC_CLASS]
        code = path.read_text(encoding="utf-8", errors="ignore")
        audit_folder = Path(rel).parts[2]
        recs.append({
            "file_path": rel, "category": cls, "code": code,
            "swc_ids": ";".join(map(str, swcs)), "class_swc_ids": ";".join(map(str, cls_swcs)),
            "interpretive": int(cls == "access_control" and set(cls_swcs) == {108}),
            "audit_folder": audit_folder, "audit_company": audit_folder.partition("-")[0],
            "project_key": project_key(audit_folder),
            "solidity_pragma": bud.declared_pragma(code),
            "imports": len(IMPORT.findall(bud.strip_comments(code))),
            "n_lines": code.count("\n") + 1,
            "hash": bud.norm_hash(code),
        })
    print(f"[DAPPSCAN] {n_ann} annotated files: {len(recs)} with exactly one of the six classes, "
          f"{n_multi} with several, {n_none} with none")

    # ── 2. exact duplicates within DAppSCAN ──
    by_hash = defaultdict(list)
    for i, r in enumerate(recs):
        by_hash[r["hash"]].append(i)
    for h, idx in by_hash.items():
        idx = sorted(idx, key=lambda i: recs[i]["file_path"])
        cls = {recs[i]["category"] for i in idx}
        for j, i in enumerate(idx):
            recs[i]["duplicates"] = len(idx) - 1
            if len(cls) > 1:
                recs[i]["inclusion_decision"] = "Excluded: duplicate with a different class"
            elif j > 0:
                recs[i]["inclusion_decision"] = "Excluded: duplicate of " + recs[idx[0]]["file_path"]
            else:
                recs[i]["inclusion_decision"] = "Included"

    # ── 3. overlap with the benchmark ──
    bench = []
    with SYNTHETIC_MANIFEST.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bench.append((row["contract_identifier"], SYNTHETIC_DIR / row["category"] / row["contract_identifier"]))
    with MANIFEST.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["inclusion_decision"] == "Included":
                bench.append((row["contract_identifier"], EXPANDED_DIR / row["category"] / row["contract_identifier"]))
    bench_hash, index, bench_sh = {}, defaultdict(list), []
    for b, (name, p) in enumerate(bench):
        code = p.read_text(encoding="utf-8", errors="ignore")
        bench_hash.setdefault(bud.norm_hash(code), name)
        sh = shingles(code)
        bench_sh.append(sh)
        for h in sh:
            index[h].append(b)
    for r in recs:
        if r["hash"] in bench_hash and r["inclusion_decision"] == "Included":
            r["inclusion_decision"] = "Excluded: duplicate of benchmark contract " + bench_hash[r["hash"]]
        r["_sh"] = shingles(r["code"])
        hits = Counter(b for h in r["_sh"] for b in index.get(h, ()))
        if hits and r["_sh"]:
            b, c = hits.most_common(1)[0]
            r["max_containment_benchmark"] = round(c / len(r["_sh"]), 3)
            r["best_benchmark_match"] = bench[b][0]
        else:
            r["max_containment_benchmark"], r["best_benchmark_match"] = 0.0, ""
    print(f"[DAPPSCAN] benchmark: {len(bench)} contracts checked for duplicates and 5-gram overlap")

    # ── 4. groups: same project, or near-copies ──
    inc = [i for i, r in enumerate(recs) if r["inclusion_decision"] == "Included"]
    uf = UnionFind(len(recs))
    first_of_project = {}
    for i in inc:
        k = recs[i]["project_key"]
        if k in first_of_project:
            uf.union(first_of_project[k], i)
        else:
            first_of_project[k] = i
    n_near = 0
    for x, i in enumerate(inc):
        si = recs[i]["_sh"]
        for j in inc[x + 1:]:
            sj = recs[j]["_sh"]
            if not si or not sj:
                continue
            common = len(si & sj)
            if common / len(si) >= 0.5 and common / len(sj) >= 0.5:
                if uf.find(i) != uf.find(j):
                    n_near += 1
                uf.union(i, j)
    roots = sorted({uf.find(i) for i in inc})
    gid = {r: f"D{n + 1:04d}" for n, r in enumerate(roots)}
    for i in inc:
        recs[i]["group_identifier"] = gid[uf.find(i)]
    print(f"[DAPPSCAN] {len(inc)} files included in {len(roots)} groups "
          f"({len(first_of_project)} projects; {n_near} merges by near-copy)")

    # ── write ──
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    cols = ["contract_identifier", "category", "inclusion_decision", "group_identifier", "file_path",
            "audit_folder", "audit_company", "project_key", "swc_ids", "class_swc_ids", "interpretive",
            "solidity_pragma", "era_declared", "imports", "n_lines", "duplicates",
            "max_containment_benchmark", "best_benchmark_match", "source_sha256"]
    rows = []
    for r in recs:
        cid = "dappscan__" + hashlib.sha1(r["file_path"].encode("utf-8")).hexdigest()[:16] + ".sol"
        r.update(contract_identifier=cid, era_declared=declared_era(r["solidity_pragma"]),
                 source_sha256=hashlib.sha256(r["code"].encode("utf-8")).hexdigest())
        r.setdefault("group_identifier", "")
        if r["inclusion_decision"] == "Included":
            dst = OUT_DIR / r["category"] / cid
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(r["code"], encoding="utf-8")
        rows.append({c: r[c] for c in cols})
    rows.sort(key=lambda r: (r["category"], r["file_path"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    incl = [r for r in rows if r["inclusion_decision"] == "Included"]
    print(f"[DAPPSCAN] decisions: {dict(Counter(r['inclusion_decision'].split(' of ')[0] for r in rows))}")
    print(f"[DAPPSCAN] included per class: {dict(sorted(Counter(r['category'] for r in incl).items()))}")
    print(f"[DAPPSCAN] interpretive (SWC-108 only): {sum(int(r['interpretive']) for r in incl)}")
    print(f"[DAPPSCAN] declared era: {dict(Counter(r['era_declared'] for r in incl))}; "
          f"files with imports: {sum(int(r['imports']) > 0 for r in incl)}")
    mc = sorted(float(r["max_containment_benchmark"]) for r in incl)
    print(f"[DAPPSCAN] 5-gram share in one benchmark contract: >=0.5 {sum(v >= 0.5 for v in mc)}, "
          f">=0.8 {sum(v >= 0.8 for v in mc)}, median {mc[len(mc) // 2]:.2f}")
    print(f"[OK] {len(incl)} contracts -> {OUT_DIR}")


if __name__ == "__main__":
    main()
