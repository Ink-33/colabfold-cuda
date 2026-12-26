#!/usr/bin/env python3
"""The accuracy rule for a named 8-bit or approximate mode: pooled over models, the paired change in the share of
acceptable interfaces (top-ranked sample, DockQ >= 0.23) must have its whole 95% interval above -2 points.

  python3 bench/foldbench/pool.py <default run>:<mode run> [<default run>:<mode run> ...]

One pair of scored run folders (score.py's) per model; a model run at several seeds, one folder a seed, is
<default>,<default>:<mode>,<mode>, its seeds' interfaces counted together and resampled with their target. The interval is a paired percentile bootstrap: 20,000 resamples
of the targets within each model, both runs of a pair on the same targets, the models then pooled over interfaces."""
import csv, math, os, sys
from decimal import Decimal, InvalidOperation
import numpy as np

FILES = ("interface_protein_protein_ost.csv", "interface_antibody_antigen_ost.csv", "interface_protein_peptide_ost.csv",
         "interface_protein_dna_dockqv2.csv", "interface_protein_rna_dockqv2.csv")
CUT, MARGIN, DRAWS = 0.23, -2.0, 20000


def _score_key(raw):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return math.inf
    return -v if math.isfinite(v) else math.inf


def _integer_id(row, field):
    # Keep the CSV number syntax and finite range, but check and convert the original
    # digits. Rounding through float can merge distinct IDs even before truncation.
    raw = row[field]
    try:
        value = Decimal(raw)
        if math.isfinite(float(raw)) and value == value.to_integral_value():
            return int(value)
    except (InvalidOperation, TypeError, ValueError):
        pass
    raise ValueError(f"{row['pdb_id']}: expected an integer {field}, got {raw!r}")


def _sample(row):
    return _integer_id(row, "seed"), _integer_id(row, "sample")


def top(run, listed=None):
    """(target, chain, chain) -> DockQ in the one sample the model ranks first of the target (ties: the lowest seed, then
    sample); an interface that sample has no score for is reported, never taken from another sample, and so is every
    interface of a target none of whose samples has a finite ranking score. Every interface the run lists is added to `listed`"""
    best, out, seen = {}, {}, set()
    rankings = {}
    with open(os.path.join(run, "eval/run/prediction_reference.csv")) as fp:
        for r in csv.DictReader(fp):
            target = r["pdb_id"]
            seed, sample = _sample(r)
            score = _score_key(r["ranking_score"])
            if math.isfinite(score):
                key = (target, seed, sample)
                if key in rankings and rankings[key] != score:
                    raise ValueError(f"conflicting ranking_score for {key}")
                rankings[key] = score
            rank = (score, seed, sample)
            if target not in best or rank < best[target]: best[target] = rank
    unranked = sorted(t for t, rank in best.items() if rank[0] == math.inf)
    for t in unranked: del best[t]      # (no sample of it has a finite score: the model ranked none first, so none stands in)
    if unranked: print(f"  {os.path.basename(os.path.normpath(run))}: {len(unranked)} targets without a finite ranking score, counted as unscored: {unranked[:4]}")
    for f in FILES:
        p = os.path.join(run, "eval/run/raw", f)
        if not os.path.exists(p): continue
        with open(p) as fp:
            for r in csv.DictReader(fp):
                k = (r["pdb_id"], r["interface_chain_id_1"], r["interface_chain_id_2"])
                seen.add(k)
                if k[0] not in best or _sample(r) != best[k[0]][1:]: continue
                if r["dockq_score"]:
                    v = float(r["dockq_score"])
                    if math.isfinite(v) and 0 <= v <= 1:
                        if k in out and out[k] != v:
                            raise ValueError(f"conflicting DockQ for {k} in top sample {best[k[0]][1:]}")
                        out[k] = v
    if listed is not None: listed |= seen
    if seen - out.keys(): print(f"  {os.path.basename(os.path.normpath(run))}: no DockQ in the top sample for {len(seen - out.keys())} interfaces: {sorted(seen - out.keys())[:4]}")
    return out


def paired_by_seed(a, b):
    """two lists of runs, the second in the order that puts each seed beside the same seed: a missing score's place in the
    union of interfaces depends on which runs are paired. Runs of other seeds stay as listed, and are named."""
    def seeds(run):
        with open(os.path.join(run, "eval/run/prediction_reference.csv")) as fp:
            return tuple(sorted({_integer_id(r, "seed") for r in csv.DictReader(fp)}))
    sa, sb = [seeds(r) for r in a], [seeds(r) for r in b]
    if sa == sb: return b
    if sorted(sa) == sorted(sb) and len(set(sb)) == len(sb): return [b[sb.index(s)] for s in sa]
    print(f"  {os.path.basename(os.path.normpath(b[0]))}: seeds {sa} against {sb}, paired as listed")
    return b


def main(pairs):
    rng, models = np.random.default_rng(0), []
    for p in pairs:
        a, b = p.split(":")
        a, b = a.split(","), b.split(",")
        if len(a) != len(b): sys.exit(f"{p}: as many default runs as mode runs")
        b = paired_by_seed(a, b)
        listed = [set() for _ in a]      # (each seed's interfaces, in either run)
        A, B = ({k + (i,): v for i, r in enumerate(rs) for k, v in top(r, listed[i]).items()} for rs in (a, b))
        b = os.path.normpath(b[0])
        keys = sorted(A.keys() | B.keys())
        if not A.keys() & B.keys(): sys.exit(f"{p}: no interface scored in both")
        if len(keys) != len(A.keys() & B.keys()):         # (an unscored one is no acceptable one: dropping it would hide a loss)
            print(f"  {os.path.basename(b)}: {len(keys) - len(A.keys() & B.keys())} interfaces scored in one run only, counted as not acceptable in the other")
        neither = {k + (i,) for i, ks in enumerate(listed) for k in ks} - set(keys)
        if neither: print(f"  {os.path.basename(b)}: {len(neither)} interfaces scored in neither run, left out: {sorted(neither)[:4]}")
        targets = sorted({k[0] for k in keys}); at = {t: i for i, t in enumerate(targets)}
        x = np.zeros((len(targets), 3))                       # interfaces, acceptable by default, acceptable in the mode
        for k in keys: x[at[k[0]]] += (1, A.get(k, 0) >= CUT, B.get(k, 0) >= CUT)
        s = np.stack([x[rng.integers(len(x), size=(1000, len(x)))].sum(1) for _ in range(DRAWS // 1000)]).reshape(-1, 3)
        models.append((os.path.basename(b), x.sum(0), s))
    def line(name, t, s):
        d = 100 * (s[:, 2] - s[:, 1]) / s[:, 0]; lo, hi = np.percentile(d, (2.5, 97.5))
        print(f"{name:32s} {int(t[0]):5d} interfaces  {100*t[1]/t[0]:5.1f}% -> {100*t[2]/t[0]:5.1f}%  {100*(t[2]-t[1])/t[0]:+5.2f} points  [{lo:+.2f}, {hi:+.2f}]")
        return lo
    for m in models: line(*m)
    lo = line("pooled", sum(m[1] for m in models), sum(m[2] for m in models))
    print("PASS" if lo > MARGIN else "FAIL", f"(the interval's low end must be above {MARGIN:g} points)")
    return 0 if lo > MARGIN else 1


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    try:
        sys.exit(main(sys.argv[1:]))
    except ValueError as exc:
        sys.exit(str(exc))
