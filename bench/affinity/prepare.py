"""Recover the ordered screening inputs from Boltzina's MF-PCBA release."""

import argparse
import csv
import io
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def records(name):
    return {s.split()[0]: s.split()[1:] for s in (HERE / name).read_text().split(">") if s.strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    rows = []
    with zipfile.ZipFile(args.archive) as z:
        for target, cids in records("subset.txt").items():
            wanted = set(cids)
            if len(wanted) != 1000 or len(cids) != 1000:
                raise ValueError(target)
            data = {}
            with z.open(f"mf-pcba_test/{target}.csv") as src:
                for r in csv.DictReader(io.TextIOWrapper(src)):
                    cid = r["CID"]
                    if cid in wanted:
                        pair = (r["neut-smiles"], {"True": 1, "False": 0}[r["target_active_v2"]])
                        if data.setdefault(cid, pair) != pair:
                            raise ValueError(f"Conflicting CID {cid}")
            if len(data) != 1000 or sum(a for _, a in data.values()) != 125:
                raise ValueError(f"Check the release for {target}")
            for cid in cids:
                rows.append((target, cid, *data[cid]))
    with args.output.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "cid", "smiles", "active"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
