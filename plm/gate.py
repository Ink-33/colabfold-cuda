"""Compare final residue states with the same tower during a single-chain fold."""
import argparse
import ast
import json
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"esmc-300m": ("ef2-fast-300m", 960), "esmc-600m": ("ef2-fast-600m", 1152),
          "esmc-6b": ("ef2-fast", 2560), "esm2-3b": ("chai1", 2560)}


def check_embeddings(data, rows, width):
    # Both paths use the same native NPY v1 writer, so even invalid outputs can match byte for byte.
    if not data.startswith(b"\x93NUMPY\x01\x00") or len(data) < 10:
        raise AssertionError("invalid NPY header")
    start = 10 + int.from_bytes(data[8:10], "little")
    if not rows or len(data) - start != rows * width * 4:
        raise AssertionError(f"expected {rows} x {width} float32 embeddings")
    try:
        header = ast.literal_eval(data[10:start].decode("ascii"))
    except (SyntaxError, ValueError) as exc:
        raise AssertionError("invalid NPY header") from exc
    expected = {"descr": "<f4", "fortran_order": False, "shape": (rows, width)}
    # Dict equality alone accepts 0 for False and floating-point dimensions.
    if (header != expected or header["fortran_order"] is not False
            or any(type(n) is not int for n in header["shape"])):
        raise AssertionError(f"unexpected embedding header: {header}")
    if not all(math.isfinite(x) for x, in struct.iter_unpack("<f", memoryview(data)[start:])):
        raise AssertionError("non-finite embedding")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--weights-dir", type=Path, default=Path.home() / ".cache/localfold")
    args = parser.parse_args()
    seq = json.loads((ROOT / "fixtures/bioemu2/6mrr.json").read_text())["sequences"][0]["protein"]["sequence"]
    fold, width = MODELS[args.model]
    port = "cf-af3" if fold == "chai1" else "cf-ef2"
    for flags in (["--f32"], ["--no-fp8"], []):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            common = [f"--sequence={seq}", f"--weights-dir={args.weights_dir.resolve()}", *flags]
            subprocess.run([ROOT / port, f"--model={fold}", *common, "--save-plm-embeddings",
                            "--steps=2", "--out=fold.pdb"], check=True, cwd=work)
            subprocess.run([ROOT / "cf-plm", f"--model={args.model}", *common, "--out=solo"], check=True, cwd=work)
            folded = (work / "fold_plm_embeddings.npy").read_bytes()
            if folded != (work / "solo_embeddings.npy").read_bytes():
                raise AssertionError((args.model, flags))
            check_embeddings(folded, len(seq), width)
            print("PASS", args.model, *flags)


if __name__ == "__main__":
    main()
