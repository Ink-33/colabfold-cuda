"""Run the three methods sequentially on one GPU, one target at a time."""

import argparse
import csv
import json
import math
import subprocess
import tempfile
import time
from itertools import permutations
from pathlib import Path

from prepare import records

FIELDS = ("affinity_pred_value", "affinity_probability_binary")


def atomic(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1))
    tmp.replace(p)


def key(r):
    return r["target"] + "_" + r["cid"]


def inputs(tmp, rows, protein, msa):
    for folder in ("yaml", "json", "torch", "cuda"):
        (tmp / folder).mkdir()
    a3m = tmp / "input.a3m"
    a3m.write_text(msa)
    for r in rows:
        n = key(r)
        lig = {"ligand": {"id": "B", "smiles": r["smiles"]}}
        for arm, aln in [("yaml", {"msa": str(a3m)}), ("json", {"unpairedMsa": msa})]:
            case = {"version": 1, "sequences": [{"protein": dict(id="A", sequence=protein, **aln)}, lig]}
            if arm == "yaml":
                case["properties"] = [{"affinity": {"binder": "B"}}]
            else:
                case.update(name=n, modelSeeds=[42], dialect="alphafold3")
            (tmp / arm / (n + "." + arm)).write_text(json.dumps(case))


def run(cmd, log, limit):
    with log.open("w") as f:
        start = time.monotonic()
        try:
            rc = subprocess.run(
                [str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=limit, check=False
            ).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    return rc, time.monotonic() - start


def result(p, rc, log):
    out = {"rc": rc}
    try:
        if rc:
            raise RuntimeError(f"process exit {rc}")
        data = json.loads(p.read_text())
        if any(isinstance(data[k], bool) for k in FIELDS):
            raise ValueError("invalid prediction")
        a, b = [float(data[k]) for k in FIELDS]
        if not (math.isfinite(a) and 0 <= b <= 1):
            raise ValueError("invalid prediction")
        out.update(value=a, prob=b)
        for k in ("tokens", "sample", "iptm"):
            if k in data:
                out[k] = data[k]
    except (RuntimeError, OSError, ValueError, TypeError, KeyError) as e:
        out.update(error=str(e), log=log)
    return out


def measure(arm, tmp, rows, args, out, chunk):
    prefix = out / f"{chunk:02d}_{arm}"
    scores = {}
    if arm == "torch":
        log = prefix.with_suffix(".log")
        cmd = [
            args.boltz,
            "predict",
            tmp / "yaml",
            "--cache",
            Path.home() / ".boltz",
            "--out_dir",
            tmp / "torch",
            "--num_workers",
            "0",
            "--recycling_steps",
            "3",
            "--sampling_steps",
            "200",
            "--diffusion_samples",
            "1",
            "--sampling_steps_affinity",
            "200",
            "--diffusion_samples_affinity",
            "3",
            "--seed",
            "42",
            "--max_msa_seqs",
            "8192",
        ]
        rc, wall = run(cmd, log, 4800)
        if rc:
            raise RuntimeError(f"official batch exit {rc}, inspect {log}")
        found = {p.name: p for p in (tmp / "torch").rglob("affinity_*.json")}
        for r in rows:
            name = key(r)
            file = "affinity_" + name + ".json"
            scores[name] = result(found.get(file, tmp / file), rc, log.name)
    else:
        server = tmp / ("server_" + arm)
        server.mkdir()
        with prefix.with_suffix(".server.log").open("w") as fp:
            start = time.monotonic()
            proc = subprocess.Popen(
                [
                    args.cuda,
                    "--model=boltz2",
                    "--weights-dir=" + str(args.weights),
                    "--serve=" + str(server),
                ],
                stdout=fp,
                stderr=subprocess.STDOUT,
            )
            try:
                while not (server / "pid").exists():
                    if proc.poll() is not None or time.monotonic() - start > 90:
                        raise RuntimeError("server not ready")
                    time.sleep(0.02)
                with prefix.with_suffix(".log").open("w") as combined:
                    for r in rows:
                        n = key(r)
                        log = tmp / (n + ".log")
                        structure = tmp / "cuda" / (n + "_" + arm + ".cif")
                        cmd = [
                            args.cuda,
                            "--model=boltz2",
                            "--weights-dir=" + str(args.weights),
                            "--job=" + str(tmp / "json" / (n + ".json")),
                            "--out=" + str(structure),
                            "--server=" + str(server),
                            "--affinity=B",
                            "--seed=42",
                            "--recycles=3",
                            "--steps=200",
                            "--samples=1",
                        ]
                        if arm == "fast":
                            cmd.append("--fast-affinity")
                        rc, duration = run(cmd, log, 300)
                        if proc.poll() is not None or rc:
                            raise RuntimeError(f"server error {rc}: {log.read_text()[-600:]}")
                        expected = f"5 recycles, 200 steps, 3 samples ({arm})"
                        if f"second pass, {expected}" not in log.read_text():
                            raise RuntimeError(f"Unexpected pocket precision: {n} (expected {expected})")
                        scores[n] = result(
                            structure.with_name(structure.stem + "_affinity.json"), rc, prefix.name + ".log"
                        )
                        scores[n]["wall"] = duration
                        print("CASE", n, rc, duration, file=combined)
                        print(log.read_text(errors="replace"), file=combined, flush=True)
                        if len(scores) >= 5 and not any("prob" in x for x in scores.values()):
                            raise RuntimeError("first five CUDA inputs failed")
                (server / "stop.tmp").write_text("quit\n")
                (server / "stop.tmp").rename(server / "stop.job")
                if proc.wait(timeout=60) != 0:
                    raise RuntimeError("server shutdown")
                wall = time.monotonic() - start
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    if not all("prob" in x for x in scores.values()):
        raise RuntimeError(f"Incomplete predictions: {prefix}")
    return {"arm": arm, "wall": wall, "scores": scores}


def main():
    targets = records("targets.fasta")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", choices=sorted(targets))
    ap.add_argument("cohort", type=Path)
    ap.add_argument("msa", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cuda", default="cf-af3")
    ap.add_argument("--boltz", default="boltz")
    ap.add_argument("--weights", required=True, type=Path)
    args = ap.parse_args()
    target = args.target
    task = sorted(targets).index(target) + 1
    with args.cohort.open() as f:
        cohort = [r for r in csv.DictReader(f) if r["target"] == target]
    if [r["cid"] for r in cohort] != records("subset.txt")[target]:
        ap.error("Wrong compound list or order")
    seq = targets[target][0]
    msa = args.msa.read_text()
    lines = msa.splitlines()
    if (
        len(lines) < 2
        or lines[1] != seq
        or len(lines) > 16384
        or len(lines) % 2
        or not all(x.startswith(">") for x in lines[::2])
    ):
        ap.error("Expected an unwrapped A3M with the target first and at most 8192 rows")
    out = args.output / target
    out.mkdir(parents=True)
    orders = list(permutations(["float32", "fast", "torch"]))
    for i in range(20):
        block = cohort[i * 50 : i * 50 + 50]
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            inputs(tmp, block, seq, msa)
            for arm in orders[(task + i) % 6]:
                info = measure(arm, tmp, block, args, out, i)
                atomic(out / f"{i:02d}_{arm}.json", info)
                print(target, i, arm, round(info["wall"], 2), flush=True)


if __name__ == "__main__":
    main()
