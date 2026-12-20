"""
smartbert_overlap_check.py
--------------------------
Exposure check for SmartBERT: which benchmark contracts occur in the corpus the
SmartBERT-v3 checkpoint was pre-trained on, and how SmartBERT compares with
CodeBERT on the contracts that do NOT occur in it. Reads saved predictions only;
nothing is trained.

The SmartBERT-v3 model card names its pre-training data as the Hugging Face
dataset web3se/smart-contract-intent-vul-dataset (MIT licence): one MySQL dump,
web3_all.sql.gz, with 90,000+ Ethereum/BSC contracts in the table `contracts`
(columns ContractAddress, SourceCode, ...). V3 was pre-trained on 80,000 of them,
so the dump is a superset of the pre-training corpus: a contract not found in it
was not seen in pre-training. (The dataset card says newlines were replaced by
spaces; in the downloaded dump most sources keep their line breaks. Sources in
Etherscan's multi-file JSON format are unpacked into their files.)

Matching, per benchmark contract:
  address  the CGT record's address (consolidated.csv, column addr), or a 0x
           address in a SmartBugs file name, equals a dump address (any chain)
  content  containment of the contract's token 5-grams in a dump contract: the
           share of the benchmark contract's 5-grams (comments removed) that also
           occur in the dump contract (comments removed on both sides; for a dump
           source without line breaks only block comments can be removed, so a
           true copy of it scores somewhat below 1).
A contract counts as EXPOSED if its address matches or its best containment is at
least --threshold (default 0.5; 0.3 and 0.7 are also reported).

    UB_PROFILE=main python smartbert_overlap_check.py --dump <path>/web3_all.sql.gz
    UB_PROFILE=main python smartbert_overlap_check.py --dump <...> --run results/main
    UB_PROFILE=main python smartbert_overlap_check.py --from-csv      # re-report, no rescan

Outputs (in <run>/analysis/): smartbert_overlap.csv (one row per contract) and
smartbert_overlap.txt (exposure counts by source, and SmartBERT vs CodeBERT
real-world macro-F1 on the unexposed contracts, pooled over repeats, with a
clone-group bootstrap interval for the difference).
"""
import argparse
import csv
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("UB_PROFILE", "main")
from analyze_results import (Data, load_run_dir, oof_predictions, macro_f1, bootstrap_weights, cm_of,  # noqa: E402
                             macro_f1_from_cm, MODEL_ORDER, MODEL_NAME)
from train.config import DATA_DIR, EXPANDED_DIR, SYNTHETIC_DIR, LABELS  # noqa: E402
from train.data_loader import load_records, subsource_of  # noqa: E402

ROOT = Path(__file__).parent.resolve()
K = 5
TOKEN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|0x[0-9a-fA-F]+|\d+|==|!=|<=|>=|&&|\|\||\+\+|--|[-+*/%=<>!&|^~?:;,.(){}\[\]]")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
LINE_COMMENT = re.compile(r"//[^\n]*")
STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}")
QUOTE_OR_ESCAPE = re.compile(r"[\\']")
FIELD_END = re.compile(r"[,)]")


def shingles(code: str, strip_line_comments: bool) -> set:
    code = BLOCK_COMMENT.sub(" ", code)
    if strip_line_comments:
        code = LINE_COMMENT.sub(" ", code)
    toks = TOKEN.findall(STRING.sub('""', code))
    return {hash(" ".join(toks[i:i + K])) for i in range(max(len(toks) - K + 1, 0))}


def unpack_source(code: str) -> str:
    """Etherscan multi-file sources ('{{...}}' or '{...}' JSON with a 'sources' map)
    -> the files' contents joined; anything else unchanged."""
    t = code.strip()
    if not t.startswith("{"):
        return code
    for cand in (t[1:-1] if t.startswith("{{") else t, t):
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        files = obj.get("sources", obj) if isinstance(obj, dict) else None
        if isinstance(files, dict):
            parts = [v.get("content", "") for v in files.values() if isinstance(v, dict)]
            if any(parts):
                return "\n".join(parts)
    return code


# ── MySQL dump reader ─────────────────────────────────────────────────────────

def _parse_values(s: str, i: int):
    """Yield the tuples of an INSERT ... VALUES (...),(...); statement starting at s[i]."""
    n = len(s)
    while i < n:
        while i < n and s[i] in " ,\n\r\t":
            i += 1
        if i >= n or s[i] == ";":
            return
        assert s[i] == "(", f"unexpected {s[i:i + 20]!r}"
        i += 1
        row, field = [], None
        while True:
            c = s[i]
            if c == "'":
                buf, i = [], i + 1
                while True:
                    c = s[i]
                    if c == "\\":
                        nxt = s[i + 1]
                        buf.append({"n": "\n", "t": "\t", "r": "\r", "0": "\0"}.get(nxt, nxt))
                        i += 2
                    elif c == "'":
                        if s[i + 1:i + 2] == "'":
                            buf.append("'")
                            i += 2
                        else:
                            i += 1
                            break
                    else:
                        j = QUOTE_OR_ESCAPE.search(s, i).start()
                        buf.append(s[i:j])
                        i = j
                field = "".join(buf)
            elif c in ",)":
                row.append(field)
                field = None
                i += 1
                if c == ")":
                    yield row
                    break
            elif c in " \n\r\t":
                i += 1
            else:
                j = FIELD_END.search(s, i).start()
                field = s[i:j].strip()
                field = None if field == "NULL" else field
                i = j


def dump_contracts(path: Path, table: str = "contracts", code_col: str = "SourceCode",
                   addr_col: str = "ContractAddress"):
    """Yield (address, code) for every row of `table` in a MySQL/MariaDB dump (.sql or
    .sql.gz). Columns are taken by name from the CREATE TABLE statement; an INSERT may
    be on one line or have one row per line (statement ends at a line ending in ';')."""
    opener = gzip.open if path.suffix == ".gz" else open
    head = re.compile(r"INSERT INTO `%s`(?:\s*\([^)]*\))?\s*VALUES\s*" % re.escape(table))
    create = "CREATE TABLE `%s`" % table
    cols, in_create = [], False
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        it = iter(f)
        for line in it:
            if line.startswith(create):
                in_create = not line.rstrip().endswith(";")
                cols = [] if in_create else re.findall(r"[(,]\s*`([^`]+)`\s", line[len(create):])
                continue
            m = head.match(line)
            if in_create and not m:
                mc = re.match(r"\s*`([^`]+)`\s", line)
                if mc:
                    cols.append(mc.group(1))
                elif line.startswith(")"):
                    in_create = False
                continue
            in_create = False
            if not m:
                continue
            parts = [line[m.end():]]
            while not parts[-1].rstrip().endswith(";"):
                parts.append(next(it))
            ci = cols.index(code_col) if code_col in cols else None
            ai = cols.index(addr_col) if addr_col in cols else None
            for row in _parse_values("".join(parts), 0):
                if ci is not None and len(row) == len(cols):
                    code = row[ci] or ""
                    addr = (row[ai] or "").strip().lower() if ai is not None else ""
                else:                                    # no usable schema: heuristic
                    strs = [x for x in row if isinstance(x, str)]
                    code = max(strs, key=len) if strs else ""
                    addr = next((x.strip().lower() for x in strs if ADDRESS.fullmatch(x.strip())), "")
                if code:
                    yield addr, code


# ── benchmark side ────────────────────────────────────────────────────────────

def benchmark_addresses(names):
    """contract name -> set of lower-case addresses known for it."""
    by_fp = defaultdict(set)
    with (DATA_DIR / "CGT" / "consolidated.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            a = (row.get("addr") or "").strip().lower()
            if ADDRESS.fullmatch(a):
                for k in ("fp_sol", "fp_sol2"):
                    if row.get(k):
                        by_fp[row[k]].add(a)
    out = {}
    for n in names:
        rest = n.split("__", 1)[1]
        if n.startswith("cgt__"):
            out[n] = by_fp.get(rest.rsplit(".", 1)[0], set())
        else:
            out[n] = {m.lower() for m in ADDRESS.findall(rest)}
    return out


def scan(a, names, labels, sources):
    """Best containment, its dump address, and address matches per benchmark contract."""
    paths = [(SYNTHETIC_DIR if s == "solidifi" else EXPANDED_DIR) / LABELS[y] / n
             for n, y, s in zip(names, labels, sources)]
    ours = [shingles(p.read_text(encoding="utf-8", errors="ignore"), True) for p in paths]
    index = defaultdict(list)
    for i, sh in enumerate(ours):
        for h in sh:
            index[h].append(i)
    universe = set(index)
    addrs = benchmark_addresses(names)
    addr_to_ids = defaultdict(list)
    for i, n in enumerate(names):
        for ad in addrs[n]:
            addr_to_ids[ad].append(i)

    best = np.zeros(len(names))
    best_addr = [""] * len(names)
    addr_hit = np.zeros(len(names), bool)
    n_dump = 0
    for addr, code in dump_contracts(Path(a.dump)):
        n_dump += 1
        if n_dump % 10000 == 0:
            print(f"  {n_dump} dump contracts scanned", flush=True)
        for i in addr_to_ids.get(addr, ()):
            addr_hit[i] = True
        code = unpack_source(code)
        common = shingles(code, "\n" in code) & universe
        if len(common) < a.min_hits:
            continue
        hits = Counter(i for h in common for i in index[h])
        for i, c in hits.items():
            cont = c / max(len(ours[i]), 1)
            if cont > best[i]:
                best[i], best_addr[i] = cont, addr
    print(f"[OVERLAP] {n_dump} dump contracts scanned")
    if n_dump == 0:
        raise SystemExit("no rows of table `contracts` found -- check the dump path and format")
    return best, best_addr, addr_hit, n_dump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", help="web3_all.sql.gz (or the unpacked .sql)")
    ap.add_argument("--from-csv", action="store_true",
                    help="reuse <run>/analysis/smartbert_overlap.csv from an earlier scan (no --dump needed)")
    ap.add_argument("--run", default=str(ROOT / "results" / "main"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-hits", type=int, default=20,
                    help="skip dump contracts sharing fewer 5-grams with the whole benchmark")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run = Path(a.run)
    out_dir = run / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = out_dir / "smartbert_overlap.csv", out_dir / "smartbert_overlap_meta.json"

    _, labels, _, sources, names = load_records()
    data = Data()
    sub = np.asarray([subsource_of(n) for n in names], dtype=object)
    if a.from_csv:
        rows = {r["contract_identifier"]: r for r in csv.DictReader(csv_path.open(encoding="utf-8"))}
        best = np.array([float(rows[n]["max_containment"]) for n in names])
        best_addr = [rows[n]["best_dump_address"] for n in names]
        addr_hit = np.array([rows[n]["address_match"] == "1" for n in names])
        n_dump = json.loads(meta_path.read_text())["n_dump"] if meta_path.exists() else "?"
    else:
        if not a.dump:
            ap.error("--dump is required unless --from-csv is given")
        best, best_addr, addr_hit, n_dump = scan(a, names, labels, sources)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["contract_identifier", "source", "label", "address_match", "max_containment",
                        "best_dump_address"])
            for i, n in enumerate(names):
                w.writerow([n, sub[i], LABELS[labels[i]], int(addr_hit[i]), f"{best[i]:.3f}", best_addr[i]])
        meta_path.write_text(json.dumps({"n_dump": n_dump, "k": K, "min_hits": a.min_hits}))

    thresholds = sorted({0.3, a.threshold, 0.7})
    L = [f"SmartBERT-v3 pre-training corpus overlap ({n_dump} dump contracts; token {K}-gram containment)",
         "A contract is EXPOSED if its address is in the corpus or its best containment >= threshold.", ""]
    for thr in thresholds:
        exp = addr_hit | (best >= thr)
        L.append(f"threshold {thr:.1f}: exposed " + ", ".join(
            f"{s} {int(exp[sub == s].sum())}/{int((sub == s).sum())}" for s in ("solidifi", "smartbugs", "cgt"))
            + f"  (address matches {int(addr_hit.sum())})")

    repeats = load_run_dir(run / "repeats")
    seeds = sorted(repeats)
    models = [m for m in MODEL_ORDER if all(m in repeats[s] for s in seeds)]
    preds = {m: [oof_predictions(repeats[s][m], data)[0] for s in seeds] for m in models}
    rw = data.masks["realworld"]
    W = bootstrap_weights(data, a.n_boot, np.random.default_rng(0), strata=("realworld",))

    def pooled(m, sel):
        return macro_f1(np.concatenate([data.y[sel]] * len(seeds)), np.concatenate([p[sel] for p in preds[m]]))

    def diff_ci(sel):
        boots = []
        for b in range(a.n_boot):
            wb = W[b][sel]
            v = [macro_f1_from_cm(sum(cm_of(data.y[sel], p[sel], wb) for p in preds[m]))
                 for m in ("smartbert", "codebert")]
            boots.append(v[0] - v[1])
        return np.percentile(boots, [2.5, 97.5])

    for thr in thresholds:
        exposed = addr_hit | (best >= thr)
        L += ["", f"Real-world macro-F1 by exposure, threshold {thr:.1f}, pooled over {len(seeds)} repeats "
                  f"(95% clone-group bootstrap interval of SmartBERT - CodeBERT):"]
        for tag, sel in (("unexposed", rw & ~exposed), ("exposed", rw & exposed), ("all real-world", rw)):
            if sel.sum() == 0:
                L.append(f"  {tag:<16} n=0")
                continue
            sb, cb = pooled("smartbert", sel), pooled("codebert", sel)
            lo, hi = diff_ci(sel)
            L.append(f"  {tag:<16} n={int(sel.sum()):>4} (SmartBugs {int((sel & (sub == 'smartbugs')).sum())}, "
                     f"CGT {int((sel & (sub == 'cgt')).sum())})  SmartBERT {sb:.3f}  CodeBERT {cb:.3f}  "
                     f"diff {sb - cb:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        sel = rw & ~exposed
        if sel.sum():
            cls = Counter(LABELS[c] for c in data.y[sel])
            L.append("    unexposed classes: " + ", ".join(f"{k} {v}" for k, v in sorted(cls.items())))
            L.append("    unexposed, all models: " + ", ".join(
                f"{MODEL_NAME[m].split(' (')[0]} {pooled(m, sel):.3f}" for m in models))
    (out_dir / "smartbert_overlap.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
