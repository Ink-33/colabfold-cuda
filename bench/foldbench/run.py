"""Fold a FoldBench subset with one AF3-family model: every target's input (msa.py) through ./cf-af3 at the
model's own run settings (--defaults: AlphaFold 3 10 recycles and 5 samples, and each other model its own), every seed
the input names (FoldBench's five), or only --seeds.

    python3 bench/foldbench/run.py --data=<dir> --subset=<subset.txt> --model=protenix2 --run=<dir> [--seeds=42]
           [--binary=./cf-af3] [-- <more cf-af3 flags>]

Writes <run>/pred/<pdb_id>/<pdb_id>.cif and its samples and JSONs, <run>/pred/<pdb_id>/fold.log, and
<run>/status.csv (a row a target: exit status, seconds, tokens). A run skips successful folds and retries the rest.
The status is "running" until the fold finishes, "timeout" on timeout and "empty" for exit 0 without a non-empty .cif.
<run>/run.json records the command, the binary's git commit and the GPU.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time


def _to_text(x):
    if x is None:
        return ""
    return x.decode(errors="replace") if isinstance(x, bytes) else x


def _sh(repo, *c):
    try:
        r = subprocess.run(c, capture_output=True, text=True, cwd=repo)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def has_output(out):
    return os.path.isfile(out) and os.path.getsize(out) > 0


def clear_stale_outputs(out_dir, pdb_id):
    # Only the generated sample patterns are globs. A run such as run[1] must never match run1.
    out_dir = glob.escape(os.fspath(out_dir))
    pdb_id = glob.escape(pdb_id)
    patterns = (
        f"{pdb_id}.cif",
        f"{pdb_id}_ranking_scores.csv",
        f"{pdb_id}_sample*.cif",
        f"{pdb_id}_seed*_sample*.cif",
        f"{pdb_id}_confidences.json",
        f"{pdb_id}_summary_confidences.json",
        f"{pdb_id}_*_confidences.json",
        f"{pdb_id}_*_summary_confidences.json",
    )
    for pat in patterns:
        for path in glob.glob(os.path.join(out_dir, pat)):
            if os.path.isfile(path):
                os.remove(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cf-af3"))
    ap.add_argument("--seeds", default="", help="these seeds alone (comma-separated), not the input's five")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds a target may take")
    args, extra = ap.parse_known_args(argv)
    extra = [a for a in extra if a != "--"]

    binary = os.path.abspath(args.binary)
    repo = os.path.dirname(binary)
    os.makedirs(os.path.join(args.run, "pred"), exist_ok=True)
    git_status = _sh(repo, "git", "status", "--porcelain", "--untracked-files=no")
    run_meta = {
        "model": args.model,
        "binary": binary,
        "commit": _sh(repo, "git", "rev-parse", "HEAD"),
        "dirty": None if git_status is None else bool(git_status),
        "gpu": _sh(repo, "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader", "-i", "0"),
        "seeds": args.seeds or "the input's",
        "extra": extra,
        "subset": os.path.abspath(args.subset),
    }
    run_json = os.path.join(args.run, "run.json")
    with open(run_json + ".part", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=1)
    os.replace(run_json + ".part", run_json)

    with open(os.path.join(args.data, "manifest.csv"), newline="") as f:
        tokens = {r["pdb_id"]: int(r["tokens"]) for r in csv.DictReader(f)}
    status_path = os.path.join(args.run, "status.csv")
    if os.path.exists(status_path):
        with open(status_path, newline="") as f:
            status = {r["pdb_id"]: r for r in csv.DictReader(f)}
    else:
        status = {}
    with open(args.subset) as f:
        targets = [t for t in f.read().split() if t]

    def folded_ok(t):
        out = os.path.join(args.run, "pred", t, f"{t}.cif")
        return has_output(out) and (t not in status or str(status[t]["exit"]) == "0")

    def record(pdb_id, code, seconds):
        status[pdb_id] = {"pdb_id": pdb_id, "exit": code, "seconds": seconds, "tokens": tokens[pdb_id]}
        target_set = set(targets)
        with open(status_path + ".part", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pdb_id", "exit", "seconds", "tokens"])
            w.writeheader()
            w.writerows(status[t] for t in dict.fromkeys(targets) if t in status)
            w.writerows(r for t, r in status.items() if t not in target_set)
        os.replace(status_path + ".part", status_path)

    for n, pdb_id in enumerate(targets, 1):
        out_dir = os.path.join(args.run, "pred", pdb_id)
        out = os.path.join(out_dir, f"{pdb_id}.cif")
        if folded_ok(pdb_id):
            continue
        os.makedirs(out_dir, exist_ok=True)
        # A fold can write outputs before failing. None may stand in for the next attempt.
        record(pdb_id, "running", "")
        clear_stale_outputs(out_dir, pdb_id)
        cmd = [binary, f"--model={args.model}", f"--job={os.path.join(args.data, 'inputs', pdb_id + '.json')}",
               "--defaults", f"--out={out}"] + ([f"--seeds={args.seeds}"] if args.seeds else []) + extra
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            code, log = r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired as e:
            code, log = "timeout", _to_text(e.stdout) + _to_text(e.stderr)
        secs = time.time() - t0
        with open(os.path.join(out_dir, "fold.log"), "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + log)
        if code == 0 and not has_output(out):
            code = "empty"
        last = log.strip().splitlines()[-1] if log.strip() else ""
        print(f"[{n}/{len(targets)}] {pdb_id} ({tokens[pdb_id]} tokens): exit {code} in {secs:.0f} s"
              + ("" if code == 0 else f"  {last[:200]}"), flush=True)
        record(pdb_id, code, f"{secs:.1f}")
    done = sum(1 for t in targets if folded_ok(t))
    print(f"{done} of {len(targets)} targets folded")
    sys.exit(0 if done == len(targets) else 1)


if __name__ == "__main__":
    main()
