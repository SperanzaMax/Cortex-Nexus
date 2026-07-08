#!/usr/bin/env python3
"""
reproduce_stats.py - Cortex-Nexus (PeerJ Computer Science, ms. 138627)
Reproduces the primary statistics reported in the paper directly from the raw
JSONL logs of the 912-cycle study (phases V3C-V6B).

Test: Wilcoxon signed-rank (two-sided) on the per-cycle Delta = Score_exp - Score_ctl.
Effect size: Cohen's d = mean(Delta) / std(Delta).

Usage:
    python3 reproduce_stats.py --data ./data
Expects the eight files:
    cycles_v3c_refinement.jsonl  cycles_v4a_tecnico.jsonl  cycles_v4b_code.jsonl
    cycles_v5a_tecnico.jsonl     cycles_v5b_tecnico.jsonl  cycles_v5c_code.jsonl
    cycles_v6a_code.jsonl        cycles_v6b_code.jsonl
Requires: scipy (pip install scipy).
"""
import argparse, glob, json, os, statistics as st
from scipy import stats


def load(path):
    with open(path, errors="ignore") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data", help="folder with the 8 JSONL files")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data, "cycles_v*.jsonl")))
    if not files:
        raise SystemExit("No cycle files found in %r" % args.data)

    header = "%-16s%-28s%4s%9s%7s%7s%9s%8s" % (
        "phase", "condition", "n", "meanD", "sd", "W", "p", "d")
    print(header)
    print("-" * len(header))

    grand = 0
    for f in files:
        rows = load(f)
        grand += len(rows)
        phase = os.path.basename(f).replace("cycles_", "").replace(".jsonl", "")
        groups = {}
        for r in rows:
            d = r.get("delta")
            if isinstance(d, (int, float)):
                key = "%s / %s" % (r.get("emotion", "-"), r.get("intensity", "-"))
                groups.setdefault(key, []).append(d)
        for cond, ds in sorted(groups.items()):
            n = len(ds)
            mean = sum(ds) / n
            sd = st.pstdev(ds) if n > 1 else 0.0
            d = mean / sd if sd else 0.0
            if n >= 3 and any(x != 0 for x in ds):
                W, p = stats.wilcoxon(ds, alternative="two-sided")
                Ws, ps = "%.0f" % W, "%.4f" % p
            else:
                Ws, ps = "-", "-"
            print("%-16s%-28s%4d%+9.3f%7.3f%7s%9s%+8.3f" % (
                phase, cond[:27], n, mean, sd, Ws, ps, d))
    print("-" * len(header))
    print("TOTAL cycles across the 8 files: %d" % grand)


if __name__ == "__main__":
    main()
