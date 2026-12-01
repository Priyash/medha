"""Paired comparison of unboundedness runs against a baseline (late share = generations 25-29).

    python research/compare_runs.py unboundedness_c2_recent30 --base unboundedness_base
"""
import argparse
import json
import random
import statistics


def late(r):
    return statistics.mean(r["scores"][25:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--base", default="unboundedness_base")
    a = ap.parse_args()
    base = json.load(open(f"results/{a.base}/runs.json"))
    rng = random.Random(0)
    for n in a.runs:
        runs = json.load(open(f"results/{n}/runs.json"))
        d = [late(x) - late(y) for x, y in zip(runs, base)]
        bs = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
        print(f"{n:22s} late {statistics.mean(late(r) for r in runs):.3f}  diff {statistics.mean(d):+.3f} "
              f"[{bs[100]:+.3f}, {bs[3899]:+.3f}]")


if __name__ == "__main__":
    main()
