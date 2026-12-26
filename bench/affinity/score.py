"""Report per-target and macro results from complete 50-compound blocks."""

import argparse
import csv
import json
import math
import statistics
from itertools import groupby
from pathlib import Path

from prepare import records

ARMS = ("torch", "float32", "fast")


def metrics(scores, labels):
    n = len(labels)
    k = n // 100
    active = sum(labels)
    below = n - active
    wins = hits = seen = 0
    for _, group in groupby(sorted(zip(scores, labels), reverse=True), key=lambda pair: pair[0]):
        ys = [y for _, y in group]
        pos = sum(ys)
        neg = len(ys) - pos
        below -= neg
        wins += pos * (below + neg / 2)
        hits += pos * min(1, max(0, k - seen) / len(ys))
        seen += len(ys)
    return wins / (active * (n - active)), (hits / k) / (active / n), hits


def ranks(values):
    result = [0.0] * len(values)
    start = 0
    for _, g in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        ids = list(g)
        for i in ids:
            result[i] = start + (len(ids) + 1) / 2
        start += len(ids)
    return result


def finite_number(x):
    # JSON booleans compare equal to 0 and 1 in Python.
    return type(x) in (int, float) and math.isfinite(x)


def score(root, t, rows):
    names = [t + "_" + r["cid"] for r in rows]
    y = [int(r["active"]) for r in rows]
    if sum(y) != 125 or any(label not in (0, 1) for label in y):
        raise ValueError(t)
    result = {}
    scores = {}
    for arm in ARMS:
        data = {}
        seconds = 0
        for i in range(20):
            p = root / t / f"{i:02d}_{arm}.json"
            d = json.loads(p.read_text())
            if d["arm"] != arm or set(d["scores"]) != set(names[i * 50 : i * 50 + 50]):
                raise ValueError(p)
            wall = d["wall"]
            if not finite_number(wall) or wall <= 0:
                raise ValueError(f"{p}: invalid wall time")
            for name, entry in d["scores"].items():
                if (
                    "error" in entry or entry.get("rc", 0) != 0
                    or not finite_number(entry.get("prob")) or not 0 <= entry["prob"] <= 1
                    or not finite_number(entry.get("value"))
                ):
                    raise ValueError(f"{p}: invalid prediction for {name}")
            data.update(d["scores"])
            seconds += wall
        prob = [data[n]["prob"] for n in names]
        scores[arm] = data
        auc, ef, hits = metrics(prob, y)
        result.update(
            {arm + "_seconds": seconds / len(y), arm + "_auroc": auc, arm + "_ef1": ef, arm + "_hits": hits}
        )
    for field in ("prob", "value"):
        values = {a: [scores[a][n][field] for n in names] for a in ARMS}
        ranked = {a: ranks(v) for a, v in values.items()}
        for a, b in (("float32", "torch"), ("fast", "torch"), ("fast", "float32")):
            prefix = field if b == "float32" else f"{a}_vs_boltz_{field}"
            result[prefix + "_rho"] = statistics.correlation(ranked[a], ranked[b])
            result[prefix + "_mae"] = statistics.mean(abs(x - y) for x, y in zip(values[a], values[b]))
    # Preserve the input order when two probabilities tie.
    top = [set(sorted(names, key=lambda n: -scores[a][n]["prob"])[:10]) for a in ("float32", "fast")]
    result["shared_top10"] = len(top[0] & top[1])
    result["max_value_diff"] = max(
        abs(scores["float32"][n]["value"] - scores["fast"][n]["value"]) for n in names
    )
    # Even finite block times and affinity values can overflow in sums and differences.
    for metric, value in result.items():
        if not math.isfinite(value):
            raise ValueError(f"{t}: non-finite {metric}")
    return result


def aggregate(k):
    if k.endswith("_hits") or k == "shared_top10":
        return sum
    if k == "max_value_diff":
        return max
    return statistics.mean


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", type=Path)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    with args.cohort.open() as f:
        cohort = list(csv.DictReader(f))
    table = {}
    for t, ids in records("subset.txt").items():
        rows = [r for r in cohort if r["target"] == t]
        if [r["cid"] for r in rows] != ids:
            raise ValueError(t)
        table[t] = score(args.root, t, rows)
    cols = list(next(iter(table.values())))
    print("target", *cols, sep=",")
    for target, row in table.items():
        print(target, *row.values(), sep=",")
    print(
        "overall",
        *[aggregate(k)(r[k] for r in table.values()) for k in cols],
        sep=",",
    )


if __name__ == "__main__":
    main()
